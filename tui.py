"""Full-screen terminal app for Possession (Textual). Run:  python possession.py [level]

Left: the level. Middle: the fly's brain, every neuron at its real position, drawn in braille;
neurons that fire flicker at their measured rates. Right: search and readout tables.
Keys: F5 whisper · w/b/t on a highlighted row = wake/bind/trace · F2 hint · F3 clear · F4 skip.
"""
import json
import math
from pathlib import Path

import numpy as np
from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.widget import Widget
from textual.widgets import Button, DataTable, Footer, Input, LoadingIndicator, Static
from textual.worker import get_current_worker

import possession as G
from brain import Brain                      # import on the main thread: brian2 installs a SIGINT handler on import
from brian2.utils.logger import BrianLogger

BrianLogger.log_level_error()                # keep brian's warnings from scribbling over the screen

SAVE = Path(__file__).parent / '.possession_save.json'
VOID, AMBER, BONE, DIM, BLOOD = '#9b7bff', '#e0a246', '#e9dfc9', '#8a7f6c', '#d0614d'

HOW = f"""[b]How it works[/]

The brain is made of named [b]neuron types[/]. Two matter most:
  [{AMBER}]LB3c[/]  sugar-tasting neurons on its tongue
  [{VOID}]MN9[/]   the motor neuron that opens its mouth. MN9 firing means the fly is eating.

[b]wake[/] turns a type ON. [b]bind[/] turns a type OFF. [b]whisper[/] (F5) runs the brain for 300 ms.
Then watch its brain light up, and read which neurons answered.

Search on the right. Highlight a row, then press [b]w[/] wake, [b]b[/] bind, [b]t[/] trace.
Click any row to trace it: see what that neuron type talks to. Tracing is free."""


# ---------------------------------------------------------------- brain map
# braille dot bits, indexed [dx][dy] inside a 2x4 cell
BITS = np.array([[0x01, 0x02, 0x04, 0x40], [0x08, 0x10, 0x20, 0x80]], dtype=np.uint8)
STYLE = {1: '#2f2924', 2: '#4a4139', 3: '#6e6355', 4: '#5b4a9e', 5: f'bold {BONE}', 6: f'bold {AMBER}',
         7: f'bold {VOID}', 8: VOID, 9: f'{BONE}'}
# 1-3 brain tissue by density · 4 bound · 5 firing · 6 woken · 7 goal neuron · 8 ripple · 9 traced


class BrainMap(Widget):
    DEFAULT_CSS = 'BrainMap { height: 1fr; }'

    def __init__(self, **kw):
        super().__init__(**kw)
        self.px = None
        self.cache = None
        self.act = None                   # (idx, hz, cat) of firing neurons
        self.glow = None
        self.target = self.woken = self.bound = self.traced = np.array([], int)
        self.labels = []                  # (text, style, idx)
        self.busy = False
        self.phase = 0.0
        self.rng = np.random.default_rng()

    def setup(self, x, y, aspect):
        self.px, self.py, self.aspect = x, y, aspect
        self.cache = None
        self.refresh()

    def on_mount(self):
        self.set_interval(1 / 12, self.tick)

    def on_resize(self):
        self.cache = None

    def show(self, idx, hz, cat):
        self.act = (idx, hz, cat)
        self.glow = np.zeros(len(idx))

    def tick(self):
        if self.act is not None and len(self.act[0]):
            fire = self.rng.random(len(self.act[0])) < self.act[1] / 12
            self.glow = np.where(fire, 1.0, self.glow * 0.55)
        if self.busy:
            self.phase = (self.phase + 0.07) % 1
        if self.px is not None:
            self.refresh()

    def layout_cells(self):
        w, h = self.size.width, self.size.height
        if self.cache and self.cache[0] == (w, h):
            return self.cache
        dw, dh = 2 * w, 4 * h
        s = min((dw - 2) / 1000, (dh - 2) / (1000 / self.aspect))
        ox, oy = (dw - 1000 * s) / 2, (dh - 1000 / self.aspect * s) / 2
        dx = np.clip((self.px * s + ox).astype(int), 0, dw - 1)
        dy = np.clip((self.py * s + oy).astype(int), 0, dh - 1)
        cell = (dy // 4) * w + dx // 2
        bit = BITS[dx % 2, dy % 4]
        dots = np.bincount(dy * dw + dx, minlength=dw * dh)
        on = np.flatnonzero(dots >= 2)                       # a dot shows tissue once 2+ neurons sit in it
        base_bits = np.zeros(w * h, np.uint8)
        np.bitwise_or.at(base_bits, (on // dw // 4) * w + (on % dw) // 2, BITS[(on % dw) % 2, (on // dw) % 4])
        dens = np.bincount(cell, minlength=w * h)
        shade = np.zeros(w * h, np.uint8)
        nz = dens[dens > 0]
        if len(nz):
            q1, q2 = np.quantile(nz, [0.4, 0.8])
            shade[dens > 0] = 1
            shade[dens > q1] = 2
            shade[dens > q2] = 3
        shade[base_bits == 0] = 0
        self.cache = ((w, h), cell, bit, base_bits, shade, s, ox, oy)
        return self.cache

    def render(self):
        if self.px is None or self.size.width < 4 or self.size.height < 2:
            return Text('')
        (w, h), cell, bit, base_bits, shade, s, ox, oy = self.layout_cells()
        bits, code = base_bits.copy(), shade.copy()

        def paint(idx, c):
            if len(idx):
                np.bitwise_or.at(bits, cell[idx], bit[idx])
                np.maximum.at(code, cell[idx], c)

        paint(self.traced, 9)
        paint(self.bound, 4)
        if self.act is not None and len(self.act[0]):
            vis = self.glow > 0.2
            idx, cat = self.act[0][vis], self.act[2][vis]
            np.bitwise_or.at(bits, cell[idx], bit[idx])
            np.maximum.at(code, cell[idx], cat)
        paint(self.target, 7)
        if self.busy:                                        # ripple spreading from what you woke
            src = self.woken if len(self.woken) else self.target
            cx = (self.px[src].mean() * s + ox) if len(src) else w
            cy = (self.py[src].mean() * s + oy) if len(src) else 2 * h
            for ring in range(3):
                r = ((self.phase + ring / 3) % 1) * max(w, h) * 1.6
                for a in np.linspace(0, 2 * math.pi, 90, endpoint=False):
                    x, y = int(cx + r * math.cos(a)), int(cy + r * math.sin(a))
                    if 0 <= x < 2 * w and 0 <= y < 4 * h:
                        c = (y // 4) * w + x // 2
                        bits[c] |= BITS[x % 2, y % 4]
                        code[c] = max(code[c], 8)

        chars = np.array([chr(0x2800 + int(b)) for b in range(256)])[bits].reshape(h, w)
        over = {}
        for text, style, idx in self.labels:                 # labels next to each group's centre
            if not len(idx):
                continue
            r, c = int(np.mean(cell[idx] // w)), int(np.mean(cell[idx] % w)) + 2
            r = min(max(r, 0), h - 1)
            for k, ch in enumerate(text):
                if 0 <= c + k < w:
                    over[(r, c + k)] = (ch, style)
        out = Text(no_wrap=True, overflow='crop')
        code2 = code.reshape(h, w)
        for r in range(h):
            run, run_style = [], None
            for c in range(w):
                if (r, c) in over:
                    ch, st = over[(r, c)]
                else:
                    ch, st = chars[r, c], STYLE.get(int(code2[r, c]))
                if st != run_style and run:
                    out.append(''.join(run), run_style)
                    run = []
                run_style = st
                run.append(ch)
            out.append(''.join(run), run_style)
            if r < h - 1:
                out.append('\n')
        return out


# ---------------------------------------------------------------- tables with keys
class TypeTable(DataTable):
    BINDINGS = [Binding('w', 'act("wake")', 'Wake'), Binding('b', 'act("bind")', 'Bind'),
                Binding('t', 'act("trace")', 'Trace')]

    def current_type(self):
        if not self.row_count:
            return None
        key = self.coordinate_to_cell_key(self.cursor_coordinate).row_key.value
        return key.split('|')[0]

    def action_act(self, kind):
        t = self.current_type()
        if t:
            self.app.do(kind, t)


# ---------------------------------------------------------------- screens
class Intro(Screen):
    def compose(self) -> ComposeResult:
        with Vertical(id='introbox'):
            yield Static(f'[b {VOID}]P O S S E S S I O N[/]\n[{DIM}]a puzzle game played on a real fruit fly brain[/]', id='logo')
            yield Static(f'[{BONE}]You are the thing in the dark. Something small has wandered close enough to touch: '
                         f'138,639 neurons, every one wired exactly as in a real fly. You can whisper to any of them. '
                         f'Nothing that happens is scripted.[/]', id='lore')
            yield Static(HOW, id='how')
            yield LoadingIndicator(id='spin')
            yield Static(f'[{DIM}]Loading 138,639 neurons and 15 million synapses…[/]', id='status')
            yield Button('Begin', id='begin', disabled=True)

    def ready(self):
        self.query_one('#spin').display = False
        self.query_one('#status', Static).update(f'[{VOID}]The brain is awake.[/]')
        b = self.query_one('#begin', Button)
        b.disabled = False
        b.focus()

    @on(Button.Pressed, '#begin')
    def begin(self):
        self.app.pop_screen()
        self.app.begin()


class Verdict(ModalScreen):
    BINDINGS = [Binding('enter', 'go', 'Continue')]

    def __init__(self, title, body, button):
        super().__init__()
        self.t, self.b, self.btn = title, body, button

    def compose(self) -> ComposeResult:
        with Vertical(id='verdict'):
            yield Static(self.t, id='vtitle')
            yield Static(self.b, id='vbody')
            yield Button(self.btn, id='vgo')

    def on_mount(self):
        self.query_one('#vgo').focus()

    @on(Button.Pressed, '#vgo')
    def action_go(self):
        self.dismiss(True)


# ---------------------------------------------------------------- app
class PossessionApp(App):
    TITLE = 'Possession'
    CSS = f"""
    Screen {{ background: #0c0a08; color: {BONE}; }}
    Intro {{ align: center middle; }}
    #introbox {{ width: 96; height: auto; padding: 1 3; border: round {VOID}; background: #14110e; }}
    #logo {{ content-align: center middle; width: 100%; margin-bottom: 1; }}
    #lore {{ margin-bottom: 1; }}
    #how {{ padding: 1 2; background: #1b1713; margin-bottom: 1; }}
    #spin {{ height: 1; color: {VOID}; }}
    #status {{ content-align: center middle; width: 100%; }}
    #begin, #vgo {{ width: 100%; margin-top: 1; background: {VOID}; color: #0c0a08; border: tall {VOID}; text-style: bold; }}
    #begin:hover, #vgo:hover {{ background: #b39bff; }}
    #begin:disabled {{ background: #1b1713; color: {DIM}; border: tall #2d2620; }}

    #top {{ height: 3; background: #14110e; border-bottom: solid #2d2620; padding: 0 1; }}
    #brand {{ width: auto; height: 3; content-align: left middle; padding: 0 1; }}
    #track {{ width: 1fr; height: 3; align: right middle; }}
    .node {{ min-width: 5; width: 5; height: 1; margin: 1 0 0 1; background: #1b1713; color: {DIM}; border: none; }}
    .node.done {{ background: #3b2c12; color: {AMBER}; }}
    .node.cur {{ background: {VOID}; color: #0c0a08; text-style: bold; }}
    .node:disabled {{ color: #3a332b; }}
    #stars {{ width: auto; height: 3; content-align: right middle; padding: 0 1 0 2; color: {AMBER}; }}

    #main {{ height: 1fr; }}
    #left {{ width: 42; background: #14110e; border-right: solid #2d2620; padding: 1 2; }}
    .eyebrow {{ color: {DIM}; margin-top: 1; }}
    #lvname {{ text-style: bold italic; color: {BONE}; }}
    #story {{ color: {BONE}; margin: 1 0; }}
    #queue {{ height: auto; min-height: 1; margin: 1 0; }}
    .chip {{ height: 1; min-width: 6; width: 100%; border: none; margin: 0 0 1 0; content-align: left middle; padding: 0 1; }}
    .chip.wake {{ background: #3b2c12; color: {AMBER}; }}
    .chip.bind {{ background: #261f45; color: {VOID}; }}
    #go {{ width: 100%; height: 3; background: #2a2150; color: {BONE}; border: tall {VOID}; text-style: bold; }}
    #go:hover {{ background: #33296a; }}
    #go.-busy {{ background: #1b1713; color: {DIM}; }}
    #minor {{ height: 3; margin-top: 1; }}
    #minor Button {{ width: 1fr; min-width: 6; height: 3; background: #1b1713; border: tall #2d2620; color: {DIM}; }}
    #hint {{ color: {VOID}; margin-top: 1; }}

    #center {{ width: 1fr; }}
    #map {{ border: round #2d2620; background: #0c0a08; }}
    #map.seize {{ border: heavy {BLOOD}; }}
    #caption {{ height: 2; padding: 0 2; color: {DIM}; }}

    #right {{ width: 54; background: #14110e; border-left: solid #2d2620; padding: 0 1; }}
    #search {{ margin-top: 1; border: tall #2d2620; background: #0c0a08; }}
    #search:focus {{ border: tall {VOID}; }}
    #results {{ height: 11; }}
    #rotitle {{ margin-top: 1; color: {DIM}; }}
    #rovalue {{ margin: 0 0 1 0; }}
    #readout {{ height: 1fr; }}
    DataTable {{ background: #14110e; }}
    DataTable > .datatable--header {{ background: #14110e; color: {DIM}; text-style: none; }}
    DataTable > .datatable--cursor {{ background: #2a2150; color: {BONE}; }}
    DataTable:focus > .datatable--cursor {{ background: #3a2f78; }}
    #cmd {{ border: tall #2d2620; background: #0c0a08; }}
    #cmd:focus {{ border: tall {VOID}; }}

    #verdict {{ width: 64; height: auto; padding: 1 3; border: round {VOID}; background: #14110e; }}
    #vtitle {{ content-align: center middle; width: 100%; text-style: bold; color: {VOID}; }}
    #vbody {{ content-align: center middle; width: 100%; margin: 1 0; }}
    Verdict {{ align: center middle; background: #0c0a08 80%; }}
    """
    BINDINGS = [Binding('f5', 'whisper', 'Whisper'), Binding('f2', 'hint', 'Hint'), Binding('f3', 'clear', 'Clear'),
                Binding('f4', 'skip', 'Skip level'), Binding('ctrl+f', 'find', 'Search'),
                Binding('ctrl+q', 'quit', 'Quit')]

    def __init__(self, start=None):
        super().__init__()
        self.start = start
        self.brain = None
        self.stars = {}
        self.lv = 0
        self.wake, self.bind = [], []
        self.left = 0
        self.hint_i = 0
        self.busy = False
        try:
            data = json.loads(SAVE.read_text())
            self.stars = {int(k): v for k, v in data.get('stars', {}).items()}
            self.lv = data.get('lv', 0)
        except (OSError, ValueError):
            pass

    def compose(self) -> ComposeResult:
        with Horizontal(id='top'):
            yield Static(f'[b]POSSESSION[/]  [{DIM}]a real fly brain · FlyWire v783[/]', id='brand')
            yield Horizontal(*[Button(str(i + 1), id=f'lv{i}', classes='node') for i in range(len(G.LEVELS))], id='track')
            yield Static('', id='stars')
        with Horizontal(id='main'):
            with VerticalScroll(id='left'):
                yield Static('', id='lvnum', classes='eyebrow')
                yield Static('', id='lvname')
                yield Static('', id='story')
                yield Static('', id='goal')
                yield Static('', id='rules')
                yield Static('YOUR WHISPER', classes='eyebrow')
                yield Vertical(id='queue')
                yield Button('WHISPER  ·  F5', id='go')
                with Horizontal(id='minor'):
                    yield Button('Hint', id='hintb')
                    yield Button('Clear', id='clearb')
                    yield Button('Skip', id='skipb')
                yield Static('', id='hint')
            with Vertical(id='center'):
                yield BrainMap(id='map')
                yield Static('', id='caption')
            with Vertical(id='right'):
                yield Input(placeholder='search neuron types: sugar, bitter, descending, MN9…', id='search')
                yield TypeTable(id='results', cursor_type='row')
                yield Static('READOUT', id='rotitle')
                yield Static(f'[{DIM}]Whisper, or click a row to trace it.[/]', id='rovalue')
                yield TypeTable(id='readout', cursor_type='row')
        yield Input(placeholder='or type a command:  wake LB3c  ·  bind CB0553  ·  trace MN9  ·  whisper', id='cmd')
        yield Footer()

    def on_mount(self):
        self.query_one('#results', DataTable).add_columns('type', 'job', 'n')
        self.push_screen(Intro())
        self.load_brain()

    @work(thread=True)
    def load_brain(self):
        brain = Brain()
        x, y, aspect = brain.positions()
        self.call_from_thread(self.loaded, brain, x, y, aspect)

    def loaded(self, brain, x, y, aspect):
        self.brain = brain
        self.query_one(BrainMap).setup(x, y, aspect)
        self.screen.ready()

    def begin(self):
        unlocked = self.unlocked()
        n = self.start if self.start is not None else self.lv
        self.start_level(max(0, min(n, unlocked, len(G.LEVELS) - 1)))
        self.search('sugar')

    # -------------------------------------------------------- level state
    def unlocked(self):
        return max([k + 1 for k in self.stars] + [0])

    def save(self):
        try:
            SAVE.write_text(json.dumps({'stars': self.stars, 'lv': self.lv}))
        except OSError:
            pass

    def start_level(self, n):
        self.lv, self.wake, self.bind, self.hint_i = n, [], [], 0
        lv = G.LEVELS[n]
        self.left = lv['whispers']
        m = self.query_one(BrainMap)
        m.act, m.traced, m.bound = None, np.array([], int), np.array([], int)
        m.target = self.idx([lv['goal'][0]]) if lv['goal'][0] != 'firing' else np.array([], int)
        m.woken = self.idx(lv['will'])
        self.query_one('#lvnum', Static).update(f'LEVEL {n + 1} OF {len(G.LEVELS)}  ·  PAR {lv["par"]}')
        self.query_one('#lvname', Static).update(lv['name'])
        self.query_one('#story', Static).update(f'[{BONE}]{lv["story"]}[/]')
        goal = f'[b {VOID}]GOAL[/]  {G.goal_plain(lv)}'
        if lv['will']:
            goal += f'\n\n[b {AMBER}]ALREADY ON[/]  it tastes {", ".join(lv["will"])} by itself'
        self.query_one('#goal', Static).update(goal)
        self.query_one('#hint', Static).update(f'[{DIM}]Try:  search sugar, highlight LB3c, press w, then F5.[/]' if n == 0 else '')
        self.query_one('#rovalue', Static).update(f'[{DIM}]Whisper, or click a row to trace it.[/]')
        self.query_one('#rotitle', Static).update('READOUT')
        self.query_one('#readout', DataTable).clear(columns=True)
        self.query_one('#caption', Static).update(f'[{DIM}]It does not know you are here. Every dot is one of its neurons, where it sits in a real fly.[/]')
        self.save()
        self.refresh_side()

    def idx(self, types):
        arrs = [self.brain.groups[t] for t in types if t in self.brain.groups]
        return np.unique(np.concatenate(arrs)) if arrs else np.array([], int)

    def refresh_side(self):
        lv = G.LEVELS[self.lv]
        dots = '●' * self.left + '○' * (lv['whispers'] - self.left)
        self.query_one('#rules', Static).update(
            f'[{DIM}]wake up to {lv["max_wake"]} · bind up to {lv["max_bind"]}[/]\n[{VOID}]{dots}[/] [{DIM}]{self.left} whispers left[/]')
        q = self.query_one('#queue')
        q.remove_children()
        chips = [Button(f'wake {t}  ✕', name=t, classes='chip wake') for t in self.wake] + \
                [Button(f'bind {t}  ✕', name=t, classes='chip bind') for t in self.bind]
        q.mount(*chips) if chips else q.mount(Static(f'[{DIM}]nothing queued[/]'))
        go = self.query_one('#go', Button)
        go.disabled = self.busy
        go.label = 'whispering…' if self.busy else 'WHISPER  ·  F5'
        go.set_class(self.busy, '-busy')
        for i in range(len(G.LEVELS)):
            b = self.query_one(f'#lv{i}', Button)
            b.set_class(i == self.lv, 'cur')
            b.set_class(i in self.stars, 'done')
            b.disabled = i > self.unlocked()
        total = sum(self.stars.values())
        self.query_one('#stars', Static).update(f'★ {total} / {3 * len(G.LEVELS)}')
        m = self.query_one(BrainMap)
        m.bound = self.idx(self.bind)
        m.woken = self.idx(self.wake + lv['will'])
        labels = []
        if lv['goal'][0] != 'firing':
            labels.append((f'◀ {lv["goal"][0]}', f'bold {VOID}', m.target))
        for t in lv['will'] + self.wake:
            labels.append((f'◀ {t}', f'bold {AMBER}', self.idx([t])))
        for t in self.bind:
            labels.append((f'✕ {t}', f'bold {VOID}', self.idx([t])))
        m.labels = labels

    # -------------------------------------------------------- actions
    def do(self, kind, name):
        if not self.brain:
            return
        t = self.brain.find(name)
        if not t:
            return self.notify(f'No neuron type called "{name}". Try searching for it.', severity='error')
        if kind == 'trace':
            return self.trace(t)
        if kind == 'drop':
            self.wake = [x for x in self.wake if x != t]
            self.bind = [x for x in self.bind if x != t]
            return self.refresh_side()
        if t in self.wake + self.bind:
            return
        nw, nb = (self.wake + [t], self.bind) if kind == 'wake' else (self.wake, self.bind + [t])
        err = G.legal(self.brain, G.LEVELS[self.lv], nw, nb)
        if err:
            return self.notify(err, severity='error')
        self.wake, self.bind = nw, nb
        self.notify(f'{kind} {t} queued. Press F5 to whisper.', timeout=2)
        self.refresh_side()

    def search(self, word):
        self.query_one('#search', Input).value = word
        tab = self.query_one('#results', DataTable)
        tab.clear()
        for t, role, n in self.brain.catalog(word)[:80]:
            tab.add_row(Text(t, style='bold'), Text(role or '—', style=DIM), str(n), key=t)

    def trace(self, t):
        self.query_one('#rotitle', Static).update(f'TRACE  ·  {t}  [{DIM}]following its wiring…[/]')
        self.trace_worker(t)

    @work(thread=True, exclusive=True, group='trace')
    def trace_worker(self, t):
        down, up = self.brain.trace(t, 10)           # scans 15M synapses: keep it off the UI thread
        if not get_current_worker().is_cancelled:
            self.call_from_thread(self.show_trace, t, down, up)

    def show_trace(self, t, down, up):
        m = self.query_one(BrainMap)
        m.traced = self.idx([t])
        self.query_one('#rotitle', Static).update(f'TRACE  ·  {t}')
        self.query_one('#rovalue', Static).update(
            f'[{DIM}]{self.brain.role.get(t, "") or "unlabeled"} · {len(self.brain.groups[t])} neuron(s) · outlined on the map[/]\n'
            f'[{AMBER}]+[/] excites   [{VOID}]−[/] silences   [{DIM}]syn = synapse count · click a row to follow it[/]')
        tab = self.query_one('#readout', DataTable)
        tab.clear(columns=True)
        tab.add_columns('', 'type', 'job', 'syn', '')
        for arrow, rows in (('→ to', down), ('← from', up)):
            for i, (x, role, syn, sign) in enumerate(rows):
                tab.add_row(Text(arrow, style=DIM), Text(x, style='bold'), Text((role or '—')[:16], style=DIM), str(syn),
                            Text('+', style=f'bold {AMBER}') if sign == '+' else Text('−', style=f'bold {VOID}'),
                            key=f'{x}|{arrow}{i}')

    def action_whisper(self):
        if self.busy or not self.brain:
            return
        self.busy = True
        m = self.query_one(BrainMap)
        m.busy = True
        self.query_one('#caption', Static).update(f'[{VOID}]You whisper into {self.brain.n:,} neurons…[/]')
        self.refresh_side()
        self.run_whisper(self.lv, list(self.wake), list(self.bind))

    @work(thread=True, exclusive=True)
    def run_whisper(self, n, wake, bind):
        lv = G.LEVELS[n]
        v, rates = G.whisper(self.brain, lv, wake, bind)
        self.call_from_thread(self.whispered, n, v, rates)

    def whispered(self, n, v, rates):
        self.busy = False
        lv = G.LEVELS[n]
        m = self.query_one(BrainMap)
        m.busy = False
        m.traced = np.array([], int)
        firing = np.flatnonzero(rates > 0)
        target, woken = set(m.target.tolist()), set(m.woken.tolist())
        cat = np.array([7 if i in target else 6 if i in woken else 5 for i in firing], np.uint8)
        m.show(firing, rates[firing], cat)
        self.left -= 1
        ok = G.met(lv, v)
        kind, op, x = lv['goal']
        got = f'{v:,.0f} neurons fired' if kind == 'firing' else f'{kind} fired {v:.0f} times per second'
        scale = 10000 if kind == 'firing' else max(100, v * 1.2, x * 2)
        width = 40
        fill, mark = min(width, int(v / scale * width)), min(width - 1, int(x / scale * width))
        bar = ''.join('│' if i == mark else ('█' if i < fill else '░') for i in range(width))
        self.query_one('#rotitle', Static).update('READOUT')
        self.query_one('#rovalue', Static).update(
            f'[b]{got}[/]\n[{VOID if ok else AMBER}]{bar}[/]\n'
            f"[{DIM}]needed {'at least' if op == '>=' else 'at most'} {x:,}[/]   "
            + (f'[b {VOID}]✓ goal reached[/]' if ok else f'[b {AMBER}]✗ not yet[/]'))
        tab = self.query_one('#readout', DataTable)
        tab.clear(columns=True)
        tab.add_columns('responding type', 'job', 'Hz', 'firing')
        for t, role, hz, frac in self.brain.responders(rates, 14):
            style = f'bold {VOID}' if t == kind else 'bold'
            tab.add_row(Text(t, style=style), Text((role or '—')[:16], style=DIM), f'{hz:.0f}', frac, key=t)
        seizure = len(firing) >= G.SEIZURE
        caption = (f'[b {BLOOD}]It convulses. {len(firing):,} neurons fire at once.[/]' if seizure else
                   f'[b {VOID}]It obeys.[/]' if ok else f'[{BONE}]It stirs.[/]' if len(firing) else f'[{DIM}]Nothing answers.[/]')
        self.query_one('#caption', Static).update(
            f'{caption}  [{DIM}]{len(firing):,} of {self.brain.n:,} neurons fired · each flickers at its measured rate[/]')
        if seizure:
            m.add_class('seize')
            self.set_timer(1.5, lambda: m.remove_class('seize'))
        self.refresh_side()
        if ok:
            self.set_timer(2.5, lambda: self.win(n))
        elif self.left <= 0:
            self.set_timer(2.5, self.lose)

    def win(self, n):
        lv = G.LEVELS[n]
        used = lv['whispers'] - self.left
        s = 3 if used <= lv['par'] else 2 if used <= lv['par'] + 2 else 1
        self.stars[n] = max(self.stars.get(n, 0), s)
        self.save()
        last = n == len(G.LEVELS) - 1
        body = f'[b {AMBER}]{"  ".join("★" * s + "☆" * (3 - s))}[/]\n\n{used} whisper(s) · par {lv["par"]}'
        if last:
            body += f'\n\n[{BONE}]It no longer knows which wants are its own.[/]\n{sum(self.stars.values())} of {3 * len(G.LEVELS)} stars'
        self.push_screen(Verdict('It obeys.', body, 'Begin again' if last else 'Next level  ⏎'),
                         lambda _: self.start_level(0 if last else n + 1))

    def lose(self):
        self.push_screen(Verdict('It slips away.', 'You ran out of whispers. It wanders off, and you wait for it to return.',
                                 'Try again  ⏎'), lambda _: self.start_level(self.lv))

    def action_hint(self):
        h = G.LEVELS[self.lv]['hints']
        self.query_one('#hint', Static).update(f'[{VOID}]{h[min(self.hint_i, len(h) - 1)]}[/]')
        self.hint_i += 1

    def action_clear(self):
        self.wake, self.bind = [], []
        self.refresh_side()

    def action_skip(self):
        self.start_level(min(len(G.LEVELS) - 1, self.lv + 1))

    def action_find(self):
        self.query_one('#search', Input).focus()

    # -------------------------------------------------------- events
    @on(Button.Pressed)
    def pressed(self, e: Button.Pressed):
        b = e.button
        if b.id == 'go':
            self.action_whisper()
        elif b.id == 'hintb':
            self.action_hint()
        elif b.id == 'clearb':
            self.action_clear()
        elif b.id == 'skipb':
            self.action_skip()
        elif b.id and b.id.startswith('lv'):
            self.start_level(int(b.id[2:]))
        elif b.has_class('chip'):
            self.do('drop', b.name)

    @on(Input.Changed, '#search')
    def searched(self, e: Input.Changed):
        if self.brain:
            self.search(e.value)

    @on(Input.Submitted, '#search')
    def search_enter(self):
        self.query_one('#results', DataTable).focus()

    @on(DataTable.RowSelected)
    def row_clicked(self, e: DataTable.RowSelected):
        self.trace(e.row_key.value.split('|')[0])

    @on(Input.Submitted, '#cmd')
    def command(self, e: Input.Submitted):
        e.input.value = ''
        cmd, _, arg = e.value.strip().partition(' ')
        cmd = cmd.lower()
        if cmd in ('wake', 'bind', 'trace', 'drop'):
            self.do(cmd, arg)
        elif cmd in ('senses', 'search', 'find'):
            self.search(arg)
        elif cmd in ('whisper', 'run', 'w'):
            self.action_whisper()
        elif cmd == 'hint':
            self.action_hint()
        elif cmd == 'clear':
            self.action_clear()
        elif cmd == 'skip':
            self.action_skip()
        elif cmd in ('quit', 'exit'):
            self.exit()
        elif cmd == 'level' and arg.isdigit() and 0 < int(arg) <= len(G.LEVELS):
            self.start_level(int(arg) - 1)
        elif cmd:
            self.notify('Commands: wake, bind, trace, drop, search, whisper, hint, clear, skip, level N, quit',
                        severity='warning')
