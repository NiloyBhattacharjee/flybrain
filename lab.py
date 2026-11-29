"""FLY LAB: put the fly in a small world and watch its real brain react, live.

You move the fly and place things. What it senses drives real sensory neurons:
  taste  (feet/mouth touching food):  sugar LB3c · bitter LB1a-d · salt LB3d · water LB3a
  touch  (bumping into glass):         head bristle neurons
  vision (a shadow swooping in):       LPLC2 looming detectors
Its brain then decides, with no script: MN9 = feeding command, DNp01 (giant fiber) = escape jump.
Smell is left out on purpose: in this model any odor input sets off a runaway in the antennal lobe.

python lab.py --check   tests the world rules without loading the brain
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
FOOD = {  # item -> (taste neuron types, glyph, style, label)
    'sugar': (['LB3c'], '▓▓', f'bold {AMBER}', 'sugar'),
    'salt': (['LB3d'], '▓▓', 'bold #f2f2f2', 'salt'),
    'bitter': (BITTER, '▓▓', 'bold #c0504d', 'bitter'),
    'poison': (['LB3c'] + BITTER, '▓▓', 'bold #9acd32', 'sugar laced with bitter'),
    'water': (['LB3a'], '≈≈', 'bold #5fa8ff', 'water'),
}
CHUNK_MS = 50
HIST = 26                  # chunks shown in the live signal sparklines
FEED_HZ, ESCAPE_HZ = 20, 60
STIM_HZ = 150


class World:
    """The arena, the fly in it, and the rules. No brain, no UI: testable on its own."""

    def __init__(self, w=44, h=20):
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

    def place(self, x, y, kind):
        if not (0 <= x < self.w and 0 <= y < self.h) or (x, y) == self.fly:
            return
        self.items.pop((x, y), None)
        self.glass.discard((x, y))
        if kind == 'glass':
            self.glass.add((x, y))
        elif kind in FOOD:
            self.items[(x, y)] = [kind, 20]

    def free(self, x, y):
        return 0 <= x < self.w and 0 <= y < self.h and (x, y) not in self.glass and (x, y) not in self.items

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

    def contact(self):
        """Food the fly is touching: under or right next to it (its feet and mouth taste)."""
        fx, fy = self.fly
        return [self.items[p][0] for p in ((fx + 1, fy), (fx - 1, fy), (fx, fy + 1), (fx, fy - 1)) if p in self.items]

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
        """Apply what the brain commanded during the last chunk. Returns a list of events."""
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
        elif mn9 >= FEED_HZ and touching and self.mouth_blocked:
            events.append('blocked')
        return events

    def neighbours(self):
        fx, fy = self.fly
        return [(fx + 1, fy), (fx - 1, fy), (fx, fy + 1), (fx, fy - 1)]

    def jump(self):
        """Giant-fiber escape: leap several cells to a random free spot, the shadow is left behind."""
        fx, fy = self.fly
        spots = [(x, y) for x in range(self.w) for y in range(self.h)
                 if self.free(x, y) and 6 <= abs(x - fx) + abs(y - fy) <= 12]
        if spots:
            self.fly = random.choice(spots)
        self.shadow = None
        self.escaped = 6

    # ---- ready-made scenarios
    def scenario(self, name):
        self.reset()
        cx, cy = self.fly
        if name in ('sugar', 'blocked', 'shadow_eat'):
            for dy in (-1, 0, 1):
                self.place(cx + 1, cy + dy, 'sugar')
            self.mouth_blocked = name == 'blocked'
        elif name == 'glass':
            for dy in (-1, 0, 1):
                self.place(cx + 3, cy + dy, 'sugar')
            for y in range(self.h):
                self.place(cx + 2, y, 'glass')
        elif name == 'poison':
            for dy in (-1, 0, 1):
                self.place(cx + 1, cy + dy, 'poison')
        elif name in ('salt', 'water', 'bitter'):
            for dy in (-1, 0, 1):
                self.place(cx + 1, cy + dy, name)
        if name in ('shadow',):
            self.shadow = 0


SCENARIOS = [
    ('sugar', 'Sugar at its feet', 'It stands on sugar. Watch the taste signal travel to the feeding command, MN9.', None),
    ('glass', 'Sugar behind glass', 'Sugar is right there, behind glass. Push the fly right (→) into the glass.', None),
    ('blocked', 'Tastes it, mouth blocked', 'Its feet are on sugar but you have covered its mouth. What does the brain do?', None),
    ('poison', 'Sugar laced with poison', 'Sugar mixed with bitter. Which signal wins?', None),
    ('shadow', 'Shadow overhead', 'Something swoops toward it. Watch the looming detectors and the giant fiber.', None),
    ('shadow_eat', 'Shadow while it eats', 'Let it start eating, then press Shadow. Food or escape?', None),
    ('salt', 'Salt', 'A salt crystal. Some salt is food to a fly.', None),
    ('water', 'Water', 'A drop of water. Watch what this model does with it.', None),
]


class Arena(Widget):
    DEFAULT_CSS = 'Arena { height: 1fr; }'

    def __init__(self, world, **kw):
        super().__init__(**kw)
        self.world = world
        self.tool = None
        self.frame = 0

    def on_mount(self):
        self.set_interval(0.25, self.blink)

    def blink(self):
        self.frame += 1
        self.refresh()

    def cell_at(self, x, y):
        w = self.world
        ox = max(0, (self.size.width - 2 * w.w) // 2)
        oy = max(0, (self.size.height - w.h) // 2)
        return (x - ox) // 2, y - oy

    def on_click(self, e):
        if self.tool:
            x, y = self.cell_at(e.x, e.y)
            self.world.place(x, y, self.tool)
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
                    glyph = FOOD[kind][1] if amount > 6 else '░░'
                    out.append(glyph, FOOD[kind][2] + bg)
                else:
                    out.append('· ', f'#2f2924{bg}')
            out.append('\n')
        return out


def spark(values, top):
    bars = ' ▁▂▃▄▅▆▇█'
    top = max(top, 1e-9)
    return ''.join(bars[min(8, int(v / top * 8 + 0.5))] for v in values)


class LabScreen(Screen):
    BINDINGS = [
        Binding('up', 'move(0,-1)', '↑', priority=True), Binding('down', 'move(0,1)', '↓', priority=True),
        Binding('left', 'move(-1,0)', '←', priority=True), Binding('right', 'move(1,0)', '→', priority=True),
        Binding('s', 'shadow', 'Shadow'), Binding('m', 'mouth', 'Block mouth'),
        Binding('space', 'pause', 'Pause'), Binding('escape', 'leave', 'Back to puzzles'),
    ]
    SIGNALS = [  # label, kind, types, colour
        ('sugar taste', 'in', ['LB3c'], AMBER), ('bitter taste', 'in', BITTER, '#c0504d'),
        ('salt taste', 'in', ['LB3d'], '#f2f2f2'), ('water taste', 'in', ['LB3a'], '#5fa8ff'),
        ('touch', 'in', TOUCH, '#7fd4e8'), ('looming (LPLC2)', 'in', ['LPLC2'], VOID),
        ('FEEDING  MN9', 'out', ['MN9'], AMBER), ('ESCAPE  giant fiber', 'out', ['DNp01'], BLOOD),
    ]

    def __init__(self, brain):
        super().__init__()
        self.brain = brain
        self.world = World()
        self.hist = {s[0]: deque([0.0] * HIST, maxlen=HIST) for s in self.SIGNALS}
        self.firing = deque([0] * HIST, maxlen=HIST)
        self.t = 0.0
        self.paused = False
        self.stop = threading.Event()
        self.story = ''
        self.note = ''

    def compose(self) -> ComposeResult:
        with Horizontal(id='labtop'):
            yield Button('◀ Puzzles', id='leave')
            yield Static(f'[b]FLY LAB[/]  [{DIM}]move the fly, place things, watch its real brain react[/]', id='labbrand')
            yield Static('', id='clock')
            yield Button('❚❚ Pause', id='pause')
        with Horizontal(id='labmain'):
            with VerticalScroll(id='lableft'):
                yield Static('SCENARIOS', classes='eyebrow')
                for key, label, _, _ in SCENARIOS:
                    yield Button(label, name=key, classes='scen')
                yield Static('PLACE  (pick, then click the arena)', classes='eyebrow')
                kinds = ['sugar', 'salt', 'bitter', 'poison', 'water', 'glass', 'erase']
                for row in (kinds[0:2], kinds[2:4], kinds[4:6], kinds[6:]):
                    with Horizontal(classes='row'):
                        for kind in row:
                            yield Button('sugar+bitter' if kind == 'poison' else kind, name=kind, classes='tool')
                yield Static('MOVE THE FLY  (or arrow keys)', classes='eyebrow')
                with Horizontal(classes='row'):
                    yield Static('', classes='gap')
                    yield Button('↑', name='0,-1', classes='mv')
                    yield Static('', classes='gap')
                with Horizontal(classes='row'):
                    yield Button('←', name='-1,0', classes='mv')
                    yield Button('↓', name='0,1', classes='mv')
                    yield Button('→', name='1,0', classes='mv')
                yield Button('Shadow attack  (s)', id='shadowb')
                yield Button('Block its mouth  (m)', id='mouthb')
                yield Button('Clear arena', id='clearb2')
            with Vertical(id='labcenter'):
                yield Arena(self.world, id='arena')
                yield Static('', id='labstory')
            with Vertical(id='labright'):
                yield Static('', id='signals')
                yield BrainMap(id='labmap')
        yield Footer()

    def on_mount(self):
        b = self.brain
        self.colour = np.full(b.n, 5, np.uint8)                       # white: anything that fires
        self.colour[np.concatenate([b.groups[t] for t in SENSOR_TYPES])] = 6   # amber: sensory neurons
        self.colour[np.concatenate([b.groups['MN9'], b.groups['DNp01']])] = 7  # violet: the two commands
        x, y, aspect = self.app.map_xy
        self.query_one('#labmap', BrainMap).setup(x, y, aspect)
        self.pick_scenario('sugar')
        self.run_brain()

    # ---- the live loop: senses -> 50 ms of brain -> reactions, forever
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
        firing = int((rates > 0).sum())
        self.firing.append(firing)
        mn9, gf = val['FEEDING  MN9'], val['ESCAPE  giant fiber']
        events = w.react(mn9, gf)
        m = self.query_one('#labmap', BrainMap)
        idx = np.flatnonzero(rates > 0)
        m.show(idx, np.maximum(rates[idx], 30), self.colour[idx])
        self.explain(val, events, firing)
        self.draw_signals(firing)
        self.query_one('#arena').refresh()

    def explain(self, val, events, firing):
        w = self.world
        tastes = [FOOD[k][3] for k in w.contact()]
        lines = []
        if 'escape' in events:
            self.note = f'[b {VOID}]ESCAPE![/] The giant fiber fired at {val["ESCAPE  giant fiber"]:.0f} Hz and it jumped away.'
        if w.shadow is not None:
            lines.append(f'A shadow looms. Looming detectors (LPLC2) fire at {val["looming (LPLC2)"]:.0f} Hz → giant fiber {val["ESCAPE  giant fiber"]:.0f} Hz.')
        if tastes:
            lines.append(f'Its feet touch [b]{", ".join(tastes)}[/].')
        if val['FEEDING  MN9'] >= FEED_HZ:
            if w.eating:
                lines.append(f'[b {AMBER}]Feeding command MN9 at {val["FEEDING  MN9"]:.0f} Hz: it is eating.[/] ({w.eaten} bites)')
            elif w.mouth_blocked:
                lines.append(f'[b {AMBER}]The brain keeps commanding "eat" (MN9 {val["FEEDING  MN9"]:.0f} Hz) but its mouth is blocked.[/] '
                             f'[{DIM}]This model has no frustration or learning, so the command does not fade.[/]')
        elif tastes:
            if any(k in ('bitter', 'poison') for k in w.contact()):
                lines.append(f'[b #c0504d]Bitter vetoes feeding: MN9 stays at {val["FEEDING  MN9"]:.0f} Hz.[/]')
            elif 'water' in w.contact():
                lines.append(f'[{DIM}]Water reaches its taste neurons, but nothing downstream answers. This model has no thirst.[/]')
            else:
                lines.append(f'Feeding command MN9 at {val["FEEDING  MN9"]:.0f} Hz.')
        if w.touch:
            lines.append('It bumps the glass: head bristle neurons fire. [dim]It can see the sugar but cannot taste it, so nothing pulls it to eat.[/]'
                         if w.items else 'It bumps the glass: head bristle neurons fire.')
        if not lines:
            lines.append(f'[{DIM}]Quiet. {firing} neurons firing. Move it (arrow keys) or place something.[/]')
        story = f'[b]{self.story}[/]\n' if self.story else ''
        self.query_one('#labstory', Static).update(story + '  '.join(lines) + (f'\n{self.note}' if self.note else ''))
        self.query_one('#clock', Static).update(
            f'[{DIM}]brain time[/] {self.t:5.2f} s  [{DIM}]· slow motion · {firing:,} neurons firing[/]')

    def draw_signals(self, firing):
        rows = [f'[{DIM}]LIVE SIGNALS  (last {HIST * CHUNK_MS / 1000:.1f} s of brain time)[/]', f'[{DIM}]senses ↓[/]']
        for k, (label, kind, _, colour) in enumerate(self.SIGNALS):
            if kind == 'out' and self.SIGNALS[k - 1][1] == 'in':
                rows.append(f'[{DIM}]brain commands ↓[/]')
            h = self.hist[label]
            rows.append(f'{label:19s} [{colour}]{spark(h, 200)}[/] {h[-1]:4.0f} Hz')
        rows.append(f'{"whole brain":19s} [{BONE}]{spark(self.firing, max(max(self.firing), 500))}[/] {firing:4d} on')
        self.query_one('#signals', Static).update('\n'.join(rows))

    # ---- controls
    def pick_scenario(self, key):
        self.world.scenario(key)
        self.note = ''
        for k, label, text, _ in SCENARIOS:
            if k == key:
                self.story = f'{label}: {text}'
        self.query_one('#mouthb', Button).label = f'{"Unblock" if self.world.mouth_blocked else "Block"} its mouth  (m)'
        self.query_one('#arena').refresh()

    def action_move(self, dx, dy):
        self.world.move(dx, dy)
        self.query_one('#arena').refresh()

    def action_shadow(self):
        if self.world.shadow is None:
            self.world.shadow = 0
            self.note = ''

    def action_mouth(self):
        self.world.mouth_blocked = not self.world.mouth_blocked
        self.query_one('#mouthb', Button).label = f'{"Unblock" if self.world.mouth_blocked else "Block"} its mouth  (m)'
        self.query_one('#arena').refresh()

    def action_pause(self):
        self.paused = not self.paused
        self.query_one('#pause', Button).label = '▶ Resume' if self.paused else '❚❚ Pause'

    def action_leave(self):
        self.stop.set()
        self.app.pop_screen()

    @on(Button.Pressed)
    def pressed(self, e: Button.Pressed):
        b = e.button
        if b.has_class('scen'):
            self.pick_scenario(b.name)
        elif b.has_class('tool'):
            arena = self.query_one('#arena', Arena)
            arena.tool = None if b.name == 'erase' and arena.tool == 'erase' else b.name
            for t in self.query('.tool'):
                t.set_class(t.name == arena.tool, 'picked')
            self.notify(f'Click the arena to place {b.label}.' if b.name != 'erase' else 'Click a cell to erase it.', timeout=2)
        elif b.has_class('mv'):
            dx, dy = map(int, b.name.split(','))
            self.action_move(dx, dy)
        elif b.id == 'shadowb':
            self.action_shadow()
        elif b.id == 'mouthb':
            self.action_mouth()
        elif b.id == 'clearb2':
            self.world.reset()
            self.story, self.note = '', ''
        elif b.id == 'pause':
            self.action_pause()
        elif b.id == 'leave':
            self.action_leave()


def check():
    w = World()
    w.scenario('glass')
    fx, fy = w.fly
    assert not w.contact(), 'sugar behind glass must not be tasted'
    w.move(1, 0)
    assert w.move(1, 0) is False and w.touch, 'glass must stop the fly and register a bump'
    assert 'LB3c' not in w.senses() and 'BM_Ant' in w.senses()
    w.scenario('sugar')
    assert w.senses().get('LB3c') == STIM_HZ
    before = sum(a for _, a in w.items.values())
    w.react(mn9=80, dnp01=0)
    assert w.eating and sum(a for _, a in w.items.values()) == before - 1, 'feeding command + contact = a bite'
    w.scenario('blocked')
    assert 'blocked' in w.react(mn9=80, dnp01=0) and not w.eating, 'blocked mouth: command but no bite'
    w.scenario('poison')
    assert set(BITTER) <= set(w.senses()) and 'LB3c' in w.senses()
    w.scenario('shadow')
    start = w.fly
    assert 0 < w.senses()['LPLC2'] <= STIM_HZ
    assert 'escape' in w.react(mn9=0, dnp01=150) and w.fly != start and w.shadow is None, 'giant fiber = jump'
    print('lab world OK')


if __name__ == '__main__':
    check()
