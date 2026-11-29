"""The fly's brain drawn in solid colour blocks: every neuron at its real position.

Each character cell is two pixels (top and bottom half block), so colours are solid and bold in any
terminal font. Resting tissue is tinted in rainbow bands by brain area; firing neurons flicker at
their measured rates in the colour of their circuit, or of their area if they belong to none.
"""
import numpy as np
from rich.text import Text
from textual.widget import Widget

VOID, AMBER, BONE, DIM, BLOOD = '#9b5cff', '#ff8c1a', '#f4f4ff', '#8f9bd0', '#ff3b3b'
PINK, RED = '#ff3df2', '#ff2e63'
GREEN, CYAN, BLUE, YELLOW, ORANGE = '#2ee86b', '#00e5ff', '#3d8bff', '#ffd60a', '#ff8c1a'
RAINBOW = ['#ff3b3b', ORANGE, YELLOW, GREEN, CYAN, BLUE, '#9b5cff', PINK]
# resting tissue, by area (left to right) and density (faint, mid, dense): dark enough that firing pops
TISSUE = [('#3a1020', '#5a1830', '#7a2040'), ('#3a2410', '#5a3818', '#7a4c20'), ('#363210', '#565018', '#766c20'),
          ('#103a20', '#185a30', '#207a40'), ('#103a40', '#185a60', '#207a80'), ('#101e48', '#182e70', '#203e98'),
          ('#24104a', '#381870', '#4c2098')]
# firing neurons that belong to no special circuit glow in the bright colour of their brain area
AREA = ['#ff5a5a', '#ffa040', '#ffe040', '#50ff8a', '#40f0ff', '#5aa0ff', '#c090ff']
COLOUR = {6: AMBER, 7: VOID, 10: PINK, 11: RED, 12: YELLOW, 13: GREEN}
# category codes from the caller: 5 firing · 6 senses · 10 pleasure · 11 pain · 12 decisions · 13 memory
# (higher code wins where several share a pixel)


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
        """Pixel of every neuron (w columns x 2h rows), and the resting tissue colour of each pixel."""
        w, h = self.size.width, self.size.height
        if self.cache and self.cache[0] == (w, h):
            return self.cache
        pw, ph = w, 2 * h
        s = min((pw - 2) / 1000, (ph - 2) / (1000 / self.aspect))
        ox, oy = (pw - 1000 * s) / 2, (ph - 1000 / self.aspect * s) / 2
        px = np.clip((self.px * s + ox).astype(int), 0, pw - 1)
        py = np.clip((self.py * s + oy).astype(int), 0, ph - 1)
        pix = py * pw + px
        dens = np.bincount(pix, minlength=pw * ph)
        shade = np.zeros(pw * ph, np.int8)
        nz = dens[dens > 0]
        if len(nz):
            q1, q2 = np.quantile(nz, [0.35, 0.75])
            shade[dens > 0] = 1
            shade[dens > q1] = 2
            shade[dens > q2] = 3
        cols = np.arange(pw * ph) % pw
        tissue = np.array([TISSUE[b][k - 1] if k else '' for b, k in zip(cols * len(TISSUE) // pw, shade)], dtype=object)
        area = np.array([AREA[b] for b in cols * len(AREA) // pw], dtype=object)
        self.cache = ((w, h), pix, tissue, area)
        return self.cache

    def render(self):
        if self.px is None or self.size.width < 4 or self.size.height < 2:
            return Text('')
        (w, h), pix, tissue, area = self.layout()
        colour = tissue.copy()
        idx = np.flatnonzero(self.glow > 0.2)
        if len(idx):
            code = np.zeros(w * 2 * h, np.int8)
            np.maximum.at(code, pix[idx], self.cat[idx])
            for p in np.flatnonzero(code):
                k = int(code[p])
                colour[p] = area[p] if k == 5 else COLOUR.get(k, area[p])
        grid = colour.reshape(2 * h, w)
        out = Text(no_wrap=True, overflow='crop')
        for r in range(h):
            top, bot = grid[2 * r], grid[2 * r + 1]
            run, run_style = [], None
            for c in range(w):
                t, b = top[c], bot[c]
                if t and b:
                    ch, st = '▀', f'{t} on {b}'
                elif t:
                    ch, st = '▀', t
                elif b:
                    ch, st = '▄', b
                else:
                    ch, st = ' ', None
                if st != run_style and run:
                    out.append(''.join(run), run_style)
                    run = []
                run_style = st
                run.append(ch)
            out.append(''.join(run), run_style)
            if r < h - 1:
                out.append('\n')
        return out
