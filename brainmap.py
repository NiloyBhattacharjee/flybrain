"""The fly's brain drawn in braille: every neuron at its real position, firing neurons flicker at their rates."""
import math

import numpy as np
from rich.text import Text
from textual.widget import Widget

VOID, AMBER, BONE, DIM, BLOOD = '#9b5cff', '#ff8c1a', '#f4f4ff', '#8f9bd0', '#ff3b3b'


# ---------------------------------------------------------------- brain map
# braille dot bits, indexed [dx][dy] inside a 2x4 cell
BITS = np.array([[0x01, 0x02, 0x04, 0x40], [0x08, 0x10, 0x20, 0x80]], dtype=np.uint8)
PINK, RED = '#ff3df2', '#ff2e63'
GREEN, CYAN, BLUE, YELLOW, ORANGE = '#2ee86b', '#00e5ff', '#3d8bff', '#ffd60a', '#ff8c1a'
RAINBOW = ['#ff3b3b', ORANGE, YELLOW, GREEN, CYAN, BLUE, '#9b5cff', PINK]
# brain tissue tinted in rainbow bands from left to right: (faint, mid, dense) per band
TISSUE = [('#5a1428', '#8a2040', '#c02c58'), ('#5a3414', '#8a5020', '#c0702c'), ('#545018', '#847c20', '#b8aa2c'),
          ('#145a2c', '#208a44', '#2cc05e'), ('#145a64', '#208a96', '#2cc0d0'), ('#182c70', '#2444a8', '#3060e0'),
          ('#381870', '#5424a8', '#7430e0')]
# firing neurons that belong to no special circuit glow in the bright colour of their brain area
AREA = ['#ff3b3b', ORANGE, YELLOW, GREEN, CYAN, BLUE, '#b07cff']
STYLE = {1: '#1c2550', 2: '#2a3670', 3: '#3c4a90', 4: '#6b5cff', 5: 'bold #ffffff', 6: f'bold {AMBER}',
         7: f'bold {VOID}', 8: VOID, 9: f'{BONE}', 10: f'bold {PINK}', 11: f'bold {RED}', 12: f'bold {YELLOW}', 13: f'bold {GREEN}'}
# 1-3 brain tissue by density · 4 bound · 5 firing · 6 senses · 7 goal neuron · 8 ripple · 9 traced
# 10 pleasure circuits · 11 pain circuits · 12 decisions (higher number wins where they overlap)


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
                    k = int(code2[r, c])
                    ch = chars[r, c]
                    if 1 <= k <= 3:
                        st = TISSUE[c * len(TISSUE) // w][k - 1]
                    elif k == 5:
                        st = f'bold {AREA[c * len(AREA) // w]}'
                    else:
                        st = STYLE.get(k)
                if st != run_style and run:
                    out.append(''.join(run), run_style)
                    run = []
                run_style = st
                run.append(ch)
            out.append(''.join(run), run_style)
            if r < h - 1:
                out.append('\n')
        return out
