"""The fly, its little world, and the live screen.  Run the app with:  python fly.py

Press a button (give it sugar, scare it, cover its mouth...) and watch its real brain decide:
  EAT?  = feeding motor neuron MN9         RUN?  = escape neuron DNp01 (the giant fiber)
What it senses drives real sensory neurons:
  taste (food touching it): sugar LB3c · bitter LB1a-d · salt LB3d · water LB3a
  touch (bumping glass): head bristle neurons      sight (a shadow coming at it): LPLC2
Smell is left out on purpose: in this model any odor input sets off a runaway in the antennal lobe.

python lab.py   tests the world rules without loading the brain
"""
import random
import threading
from collections import deque

import numpy as np
from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widget import Widget
from textual.widgets import Button, Footer, Static

from brainmap import BrainMap, VOID, AMBER, BONE, DIM, BLOOD

BITTER = ['LB1a', 'LB1b', 'LB1c', 'LB1d']
TOUCH = ['BM_Ant', 'BM_Fr', 'BM_FrOr', 'BM_Hau']
SENSOR_TYPES = ['LB3c', 'LB3d', 'LB3a', 'LPLC2'] + BITTER + TOUCH
FOOD = {  # kind -> (taste neuron types, glyph, style)
    'sugar': (['LB3c'], '▓▓', f'bold {AMBER}'),
    'salt': (['LB3d'], '▓▓', 'bold #f2f2f2'),
    'bitter': (BITTER, '▓▓', 'bold #c0504d'),
    'water': (['LB3a'], '≈≈', 'bold #5fa8ff'),
}
CHUNK_MS = 50
FEED_HZ, ESCAPE_HZ = 20, 60
STIM_HZ = 150
HIST = 26


class World:
    """The arena, the fly in it, and the rules. No brain, no UI: testable on its own."""

    def __init__(self, w=36, h=15):
        self.w, self.h = w, h
        self.reset()

    def reset(self):
        self.items = {}            # (x, y) -> [kind, amount]
        self.glass = set()
        self.fly = (self.w // 2, self.h // 2)
        self.mouth_blocked = False
        self.shadow = None         # chunks since the shadow appeared, or None
        self.touch = 0             # chunks of touch input left after a bump
        self.eating = False
        self.escaped = 0           # chunks to show the escape flash
        self.eaten = 0

    def free(self, x, y):
        return 0 <= x < self.w and 0 <= y < self.h and (x, y) not in self.glass and (x, y) not in self.items and (x, y) != self.fly

    def neighbours(self):
        fx, fy = self.fly
        return [(fx + 1, fy), (fx - 1, fy), (fx, fy - 1), (fx, fy + 1)]

    # ---- the buttons
    def give(self, kind):
        """Put some food right against the fly (on the first free side)."""
        for p in self.neighbours():
            if self.free(*p):
                self.items[p] = [kind, 20]
                return True
        return False

    def take_food(self):
        self.items.clear()

    def glass_in_front(self):
        """Move its food a few steps away and stand a glass wall in between."""
        kinds = [k for k, _ in self.items.values()] or ['sugar']
        self.items.clear()
        self.glass.clear()
        fx, fy = self.fly
        for i, kind in enumerate(kinds[:3]):
            y = fy - 1 + i
            if 0 <= y < self.h and fx + 3 < self.w:
                self.items[(fx + 3, y)] = [kind, 20]
        for y in range(self.h):
            if fx + 2 < self.w:
                self.glass.add((fx + 2, y))

    def scare(self):
        if self.shadow is None:
            self.shadow = 0

    def move(self, dx, dy):
        """Step the fly. Glass stops it and it feels the bump. Returns True if it moved."""
        x, y = self.fly[0] + dx, self.fly[1] + dy
        if (x, y) in self.glass:
            self.touch = 4
            return False
        if self.free(x, y):
            self.fly = (x, y)
            return True
        return False

    # ---- senses in, decisions out
    def contact(self):
        return sorted({self.items[p][0] for p in self.neighbours() if p in self.items})

    def loom(self):
        return 0.0 if self.shadow is None else min(1.0, (self.shadow + 1) / 8)

    def senses(self):
        """{neuron type: Hz} for what the fly senses right now."""
        rates = {}
        for kind in self.contact():
            for t in FOOD[kind][0]:
                rates[t] = STIM_HZ
        if self.touch:
            for t in TOUCH:
                rates[t] = STIM_HZ
        if self.shadow is not None:
            rates['LPLC2'] = STIM_HZ * self.loom()
        return rates

    def react(self, mn9, dnp01):
        """Apply what the brain decided during the last chunk. Returns a list of events."""
        events = []
        self.touch = max(0, self.touch - 1)
        self.escaped = max(0, self.escaped - 1)
        if self.shadow is not None:
            self.shadow += 1
        if dnp01 >= ESCAPE_HZ and self.shadow is not None:
            self.jump()
            events.append('escape')
        touching = [p for p in self.neighbours() if p in self.items]
        self.eating = mn9 >= FEED_HZ and bool(touching) and not self.mouth_blocked
        if self.eating:
            p = touching[0]
            self.items[p][1] -= 1
            self.eaten += 1
            if self.items[p][1] <= 0:
                del self.items[p]
                events.append('finished')
        return events

    def jump(self):
        """Giant-fiber escape: leap to a random free spot well away; the shadow is left behind."""
        fx, fy = self.fly
        spots = [(x, y) for x in range(self.w) for y in range(self.h)
                 if self.free(x, y) and 6 <= abs(x - fx) + abs(y - fy) <= 12]
        if spots:
            self.fly = random.choice(spots)
        self.shadow = None
        self.escaped = 6


class Arena(Widget):
    DEFAULT_CSS = 'Arena { height: 1fr; }'

    def __init__(self, world, **kw):
        super().__init__(**kw)
        self.world = world
        self.frame = 0

    def on_mount(self):
        self.set_interval(0.25, self.blink)

    def blink(self):
        self.frame += 1
        self.refresh()

    def render(self):
        w = self.world
        ox = max(0, (self.size.width - 2 * w.w) // 2)
        oy = max(0, (self.size.height - w.h) // 2)
        loom = w.loom()
        out = Text(no_wrap=True, overflow='crop')
        out.append('\n' * oy)
        fx, fy = w.fly
        for y in range(w.h):
            out.append(' ' * ox)
            for x in range(w.w):
                shade = w.shadow is not None and (x - fx) ** 2 + ((y - fy) * 2) ** 2 <= (1 + 7 * loom) ** 2 * 4
                bg = ' on #1d1830' if shade else ''
                if (x, y) == w.fly:
                    if w.escaped:
                        out.append('✶ ', f'bold {VOID}{bg}')
                    elif w.eating:
                        out.append('Ж' + ('▸' if self.frame % 2 else '›'), f'bold {AMBER}{bg}')
                    elif w.mouth_blocked:
                        out.append('Ж■', f'bold {BONE}{bg}')
                    else:
                        out.append('Ж ', f'bold {BONE}{bg}')
                elif (x, y) in w.glass:
                    out.append('║ ', f'bold #7fd4e8{bg}')
                elif (x, y) in w.items:
                    kind, amount = w.items[(x, y)]
                    out.append(FOOD[kind][1] if amount > 6 else '░░', FOOD[kind][2] + bg)
                else:
                    out.append('· ', f'#2f2924{bg}')
            out.append('\n')
        return out


def spark(values, top):
    bars = ' ▁▂▃▄▅▆▇█'
    top = max(top, 1e-9)
    return ''.join(bars[min(8, int(v / top * 8 + 0.5))] for v in values)


ACTIONS = [  # button id, label
    ('sugar', 'Give it sugar'), ('salt', 'Give it salt'), ('bitter', 'Give it bitter poison'),
    ('water', 'Give it water'), ('scare', 'Scare it (a shadow)'), ('mouth', 'Cover its mouth'),
    ('glass', 'Put glass in front'), ('take', 'Take the food away'), ('reset', 'Start over'),
]


class LabScreen(Screen):
    BINDINGS = [
        Binding('up', 'move(0,-1)', 'Move fly', priority=True), Binding('down', 'move(0,1)', show=False, priority=True),
        Binding('left', 'move(-1,0)', show=False, priority=True), Binding('right', 'move(1,0)', show=False, priority=True),
        Binding('space', 'pause', 'Pause'), Binding('ctrl+q', 'app.quit', 'Quit'),
    ]
    SIGNALS = [  # label, kind, types, colour
        ('tastes sugar', 'in', ['LB3c'], AMBER), ('tastes bitter', 'in', BITTER, '#c0504d'),
        ('tastes salt', 'in', ['LB3d'], '#f2f2f2'), ('tastes water', 'in', ['LB3a'], '#5fa8ff'),
        ('feels touch', 'in', TOUCH, '#7fd4e8'), ('sees shadow', 'in', ['LPLC2'], VOID),
        ('EAT    (MN9)', 'out', ['MN9'], AMBER), ('RUN    (giant fiber)', 'out', ['DNp01'], BLOOD),
    ]

    def __init__(self, brain, map_xy):
        super().__init__()
        self.brain, self.map_xy = brain, map_xy
        self.world = World()
        self.hist = {s[0]: deque([0.0] * HIST, maxlen=HIST) for s in self.SIGNALS}
        self.t = 0.0
        self.paused = False
        self.stop = threading.Event()
        self.flash = ''           # a one-off message, e.g. after an escape

    def compose(self) -> ComposeResult:
        with Horizontal(id='top'):
            yield Static(f'[b]FLY BRAIN LAB[/]  [{DIM}]a real fruit fly brain · 138,639 neurons, wired as in a real fly[/]', id='brand')
            yield Static('', id='clock')
            yield Button('Pause', id='pause')
        with Horizontal(id='main'):
            with VerticalScroll(id='left'):
                yield Static('WHAT DO YOU WANT TO DO?', classes='eyebrow')
                for key, label in ACTIONS:
                    yield Button(label, id=f'a_{key}', classes='act')
                yield Static(f'[{DIM}]Arrow keys move the fly.\nPress buttons one after another to combine things.[/]', id='tip')
            with Vertical(id='center'):
                yield Arena(self.world, id='arena')
                with Horizontal(id='decide'):
                    yield Static('', id='eat', classes='box')
                    yield Static('', id='run', classes='box')
                yield Static('', id='why')
            with Vertical(id='right'):
                yield Static('', id='signals')
                yield Static(f'[{DIM}]ITS BRAIN RIGHT NOW  (each dot = one neuron)[/]', id='maplabel')
                yield BrainMap(id='map')
        yield Footer()

    def on_mount(self):
        b = self.brain
        self.colour = np.full(b.n, 5, np.uint8)                                  # white: anything firing
        self.colour[np.concatenate([b.groups[t] for t in SENSOR_TYPES])] = 6     # amber: its senses
        self.colour[np.concatenate([b.groups['MN9'], b.groups['DNp01']])] = 7    # violet: EAT and RUN
        self.query_one(BrainMap).setup(*self.map_xy)
        self.query_one('#eat', Static).update(self.box('EAT?', False, 0, AMBER))
        self.query_one('#run', Static).update(self.box('RUN?', False, 0, BLOOD))
        self.query_one('#why', Static).update(f'[{DIM}]It is just standing there. Press a button on the left.[/]')
        self.run_brain()

    # ---- live loop: what it senses -> 50 ms of brain -> what it does
    @work(thread=True, exclusive=True, group='lab')
    def run_brain(self):
        b = self.brain
        b.live_start(SENSOR_TYPES)
        try:
            while not self.stop.is_set():
                if self.paused:
                    self.stop.wait(0.1)
                    continue
                rates = b.live_step(self.world.senses(), CHUNK_MS)
                self.app.call_from_thread(self.after_chunk, rates)
        finally:
            b.live_stop()

    def after_chunk(self, rates):
        b, w = self.brain, self.world
        self.t += CHUNK_MS / 1000
        val = {}
        for label, _, types, _ in self.SIGNALS:
            val[label] = max(b.type_rate(rates, t) for t in types)
            self.hist[label].append(val[label])
        eat, run = val['EAT    (MN9)'], val['RUN    (giant fiber)']
        events = w.react(eat, run)
        idx = np.flatnonzero(rates > 0)
        self.query_one(BrainMap).show(idx, np.maximum(rates[idx], 30), self.colour[idx])
        if 'escape' in events:
            self.flash = f'[b {VOID}]It ran! Its escape neuron fired at {run:.0f} Hz and it jumped away from the shadow.[/]'
        self.query_one('#eat', Static).update(self.box('EAT?', eat >= FEED_HZ, eat, AMBER))
        self.query_one('#run', Static).update(self.box('RUN?', run >= ESCAPE_HZ, run, BLOOD))
        self.query_one('#why', Static).update(self.explain(eat, run))
        self.draw_signals(int((rates > 0).sum()))
        self.query_one('#clock', Static).update(f'[{DIM}]brain time[/] {self.t:5.2f} s  [{DIM}]· running in slow motion[/]')
        self.query_one('#arena').refresh()

    @staticmethod
    def box(title, yes, hz, colour):
        word = f'[b {colour}]YES[/]' if yes else f'[{DIM}]no[/]'
        bar = '█' * min(20, int(hz / 10)) + f'[{DIM}]' + '░' * (20 - min(20, int(hz / 10))) + '[/]'
        return f'[b]{title}[/]  {word}\n[{colour}]{bar}[/]  [{DIM}]{hz:3.0f} Hz[/]'

    def explain(self, eat, run):
        w = self.world
        tastes = w.contact()
        lines = []
        if w.shadow is not None:
            lines.append('A shadow is coming at it. Its eyes\' looming detectors fire, and they drive the escape neuron.')
        if tastes:
            lines.append(f'It is touching [b]{" and ".join(tastes)}[/], so its taste neurons fire.')
        if eat >= FEED_HZ:
            if w.eating:
                lines.append(f'[b {AMBER}]Its brain says EAT, and it eats.[/] ({w.eaten} bites so far)')
            elif w.mouth_blocked:
                lines.append(f'[b {AMBER}]Its brain keeps saying EAT, but its mouth is covered, so it can\'t.[/] '
                             f'[{DIM}](This model has no frustration or memory, so the urge never fades.)[/]')
        elif tastes:
            if 'bitter' in tastes and ('sugar' in tastes or 'salt' in tastes):
                lines.append(f'[b #c0504d]The bitter taste cancels the urge to eat.[/]')
            elif 'bitter' in tastes:
                lines.append('Bitter alone: no urge to eat.')
            elif tastes == ['water']:
                lines.append(f'Water reaches its taste neurons, but nothing downstream responds. [{DIM}](This model has no thirst.)[/]')
            if w.shadow is not None and ('sugar' in tastes or 'salt' in tastes):
                lines.append(f'[b {BLOOD}]Fear wins over food: the shadow shuts down the urge to eat.[/]')
        if w.touch:
            lines.append('It bumped into the glass and feels it on its head.'
                         + (' It can\'t reach the food, so it can\'t taste it, and its brain doesn\'t want to eat.' if w.items else ''))
        if w.glass and w.items and not tastes and not w.touch:
            lines.append(f'The food is behind glass. Use the arrow keys to walk it into the glass.')
        if self.flash:
            lines.append(self.flash)
            if not w.escaped:
                self.flash = ''
        return '\n'.join(lines) or f'[{DIM}]Nothing is happening to it, so its brain is quiet. Press a button on the left.[/]'

    def draw_signals(self, firing):
        rows = [f'[b]WHAT IT SENSES[/]']
        for k, (label, kind, _, colour) in enumerate(self.SIGNALS):
            if kind == 'out' and self.SIGNALS[k - 1][1] == 'in':
                rows.append(f'\n[b]WHAT ITS BRAIN DECIDES[/]')
            h = self.hist[label]
            rows.append(f'{label:21s}[{colour}]{spark(h, 200)}[/] {h[-1]:4.0f} Hz')
        rows.append(f'\n[{DIM}]{firing:,} of {self.brain.n:,} neurons firing[/]')
        self.query_one('#signals', Static).update('\n'.join(rows))

    # ---- buttons and keys
    @on(Button.Pressed)
    def pressed(self, e: Button.Pressed):
        bid = e.button.id or ''
        w = self.world
        if bid == 'pause':
            return self.action_pause()
        key = bid.removeprefix('a_')
        if key in FOOD:
            if not w.give(key):
                self.notify('There is no room next to it. Take the food away first.', severity='warning')
        elif key == 'scare':
            w.scare()
        elif key == 'mouth':
            w.mouth_blocked = not w.mouth_blocked
            e.button.label = 'Uncover its mouth' if w.mouth_blocked else 'Cover its mouth'
        elif key == 'glass':
            w.glass_in_front()
        elif key == 'take':
            w.take_food()
        elif key == 'reset':
            w.reset()
            self.query_one('#a_mouth', Button).label = 'Cover its mouth'
        self.flash = ''
        self.query_one('#arena').refresh()

    def action_move(self, dx, dy):
        self.world.move(dx, dy)
        self.query_one('#arena').refresh()

    def action_pause(self):
        self.paused = not self.paused
        self.query_one('#pause', Button).label = 'Resume' if self.paused else 'Pause'


def check():
    w = World()
    assert w.give('sugar') and w.contact() == ['sugar'] and w.senses()['LB3c'] == STIM_HZ
    w.react(mn9=80, dnp01=0)
    assert w.eating and w.eaten == 1, 'EAT command + food touching = a bite'
    w.mouth_blocked = True
    w.react(mn9=80, dnp01=0)
    assert not w.eating, 'covered mouth: the command but no bite'
    w.mouth_blocked = False
    w.give('bitter')
    assert set(BITTER) <= set(w.senses()) and 'LB3c' in w.senses(), 'sugar and bitter both tasted'
    w.glass_in_front()
    assert not w.contact() and {k for k, _ in w.items.values()} == {'sugar', 'bitter'}, 'food moved behind glass'
    w.move(1, 0)
    assert w.move(1, 0) is False and 'BM_Ant' in w.senses(), 'glass stops it and it feels the bump'
    w.take_food()
    assert not w.items
    w.reset()
    w.scare()
    start = w.fly
    assert 0 < w.senses()['LPLC2'] <= STIM_HZ
    assert 'escape' in w.react(mn9=0, dnp01=150) and w.fly != start and w.shadow is None, 'RUN command = jump'
    w.reset()
    for _ in range(4):
        w.give('salt')
    assert not w.give('salt'), 'only four sides to put food on'
    print('lab world OK')


if __name__ == '__main__':
    check()
