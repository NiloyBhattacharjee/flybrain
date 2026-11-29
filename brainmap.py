"""The fly's brain: every neuron at its real position, sharp and in colour.

Each character cell is a 2x4 braille dot grid (fine detail) on a coloured background (strong colour).
Resting tissue: lighter dots on a dark tint of its brain area's rainbow colour. A cell with a firing
neuron glows: bright dots in its circuit's colour (or its area's, if it belongs to no circuit) on a deep
shade of that colour. Neurons flicker at their measured rates.
"""
import numpy as np
from rich.text import Text
from textual.widget import Widget

VOID, AMBER, BONE, DIM, BLOOD = '#9b5cff', '#ff8c1a', '#f4f4ff', '#8f9bd0', '#ff3b3b'
PINK, RED = '#ff3df2', '#ff2e63'
GREEN, CYAN, BLUE, YELLOW, ORANGE = '#2ee86b', '#00e5ff', '#3d8bff', '#ffd60a', '#ff8c1a'
RAINBOW = ['#ff3b3b', ORANGE, YELLOW, GREEN, CYAN, BLUE, '#9b5cff', PINK]
AREA = ['#ff5a5a', '#ffa040', '#ffe040', '#50ff8a', '#40f0ff', '#5aa0ff', '#c090ff']   # brain areas, left to right
COLOUR = {6: AMBER, 7: VOID, 10: PINK, 11: RED, 12: YELLOW, 13: GREEN}
# category codes from the caller: 5 firing · 6 senses · 10 pleasure · 11 pain · 12 decisions · 13 memory
# (higher code wins where several share a cell)
BITS = np.array([[0x01, 0x02, 0x04, 0x40], [0x08, 0x10, 0x20, 0x80]], dtype=np.uint8)   # braille dot bits [dx][dy]
CHARS = np.array([chr(0x2800 + b) for b in range(256)])


def shade(hex_colour, f):
    """The colour scaled toward black (f < 1) or toward white (f > 1)."""
    r, g, b = (int(hex_colour[i:i + 2], 16) for i in (1, 3, 5))
    if f <= 1:
        r, g, b = (int(c * f) for c in (r, g, b))
    else:
        r, g, b = (int(c + (255 - c) * (f - 1)) for c in (r, g, b))
    return f'#{r:02x}{g:02x}{b:02x}'


class BrainMap(Widget):
    DEFAULT_CSS = 'BrainMap { height: 1fr; }'

    def __init__(self, **kw):
        super().__init__(**kw)
        self.px = None
        self.cache = None
        self.act = None                   # (idx, hz) of neurons firing in the latest brain update
        self.glow = None
        self.rng = np.random.default_rng()

    def setup(self, x, y, aspect):
        self.px, self.py, self.aspect = x, y, aspect
        self.glow = np.zeros(len(x))            # per neuron: 1 just fired, fades each tick
        self.cat = np.zeros(len(x), np.int8)     # per neuron: colour category from the last update
        self.cache = None
        self.refresh()

    def on_mount(self):
        self.set_interval(1 / 12, self.tick)

    def on_resize(self):
        self.cache = None

    def show(self, idx, hz, cat):
        """New firing rates from the brain. Glow persists across updates, so nothing blinks out."""
        self.act = (idx, hz)
        self.cat[idx] = cat
        self._fire()

    def _fire(self):
        if self.act is not None and len(self.act[0]):
            idx, hz = self.act
            self.glow[idx[self.rng.random(len(idx)) < np.maximum(hz, 30) / 12]] = 1.0

    def tick(self):
        if self.px is None:
            return
        self.glow *= 0.55
        self._fire()
        self.refresh()

    def layout(self):
        """Cell and dot of every neuron, resting dots per cell, and each cell's resting colours."""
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
        base = np.zeros(w * h, np.uint8)
        np.bitwise_or.at(base, (on // dw // 4) * w + (on % dw) // 2, BITS[(on % dw) % 2, (on // dw) % 4])
        dens = np.bincount(cell, minlength=w * h)
        level = np.zeros(w * h, np.int8)
        nz = dens[dens > 0]
        if len(nz):
            q1, q2 = np.quantile(nz, [0.35, 0.75])
            level[dens > 0] = 1
            level[dens > q1] = 2
            level[dens > q2] = 3
        area = np.array([AREA[b] for b in (np.arange(w * h) % w) * len(AREA) // w], dtype=object)
        styles = {}
        for k, (fg_f, bg_f) in {1: (0.55, 0.14), 2: (0.7, 0.2), 3: (0.85, 0.27)}.items():
            styles[k] = np.array([f'{shade(a, fg_f)} on {shade(a, bg_f)}' for a in area], dtype=object)
        rest = np.array([styles[k][i] if k else None for i, k in enumerate(level)], dtype=object)
        self.cache = ((w, h), cell, bit, base, rest, area)
        return self.cache

    def render(self):
        if self.px is None or self.size.width < 4 or self.size.height < 2:
            return Text('')
        (w, h), cell, bit, base, rest, area = self.layout()
        bits, style = base.copy(), rest.copy()
        idx = np.flatnonzero(self.glow > 0.2)
        if len(idx):
            np.bitwise_or.at(bits, cell[idx], bit[idx])
            code = np.zeros(w * h, np.int8)
            np.maximum.at(code, cell[idx], self.cat[idx])
            for c in np.flatnonzero(code):
                col = area[c] if code[c] == 5 else COLOUR.get(int(code[c]), area[c])
                style[c] = f'bold {shade(col, 1.25)} on {shade(col, 0.42)}'
        chars = CHARS[bits]
        out = Text(no_wrap=True, overflow='crop')
        for r in range(h):
            run, run_style = [], None
            for c in range(r * w, (r + 1) * w):
                st = style[c]
                if st != run_style and run:
                    out.append(''.join(run), run_style)
                    run = []
                run_style = st
                run.append(chars[c] if st else ' ')
            out.append(''.join(run), run_style)
            if r < h - 1:
                out.append('\n')
        return out
