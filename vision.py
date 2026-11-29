"""Real vision: the fly's eyes render the 3D arena, a connectome-constrained eye model (flyvis,
Lappalainen et al. 2024, Nature) turns the pictures into motion-detector (T4/T5) activity, and that
activity drives the same T4/T5 neurons in the whole-brain spiking model, which carries it on to the
looming detectors (LPLC2, LC4) and the escape neuron.

Why two models: the whole-brain model's spiking neurons cannot compute visual motion (eye cells use
graded voltages and precise delays), so light on its photoreceptors stops at the first relay layer.
flyvis models the optic lobe with graded neurons trained to see motion; the whole-brain model does
everything downstream.

Status: experimental, not used by the game. The pipeline runs, but looming selectivity fails: receding
and sweeping dark objects drive the escape neuron as much as or more than looming ones, and it runs
about 3x slower than real time. The likely culprit is the mapping: each FlyWire T4/T5 cell is matched
to a flyvis column by its position on the lobula plate sheet (principal axes), which gets the eye's
orientation only up to an arbitrary rotation, so motion directions land on the wrong LPLC2 dendrites.
FlyWire's published visual column assignments (Matsliah et al. 2024) would give the true mapping.

    python vision.py     # self-check: looming vs receding vs sweep, eye -> brain -> escape neuron
"""
import os
import warnings

import numpy as np

warnings.filterwarnings('ignore')
import h5py
import datamate.directory
import datamate.io


def _write_h5(path, val):
    """datamate deletes an h5 file it still holds open, which fails on Windows; write it plainly."""
    val = np.asarray(val)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    with h5py.File(path, libver='latest', mode='w') as f:
        f['data'] = val


datamate.io._write_h5 = datamate.directory._write_h5 = _write_h5
import logging
logging.getLogger('flyvis').setLevel(logging.WARNING)
import torch
import flyvis
from flyvis import NetworkView
from flyvis.datasets.rendering import BoxEye

from brain import annotation

SUB = ['T4a', 'T4b', 'T4c', 'T4d', 'T5a', 'T5b', 'T5c', 'T5d']
DT = 1 / 50                 # flyvis integration step (s)
GAIN, MAX_HZ = 200.0, 250.0  # T4/T5 activity above rest -> firing rate of the matching FlyWire cells
ADAPT = 0.99                # light adaptation (slow, ~5 s): running mean luminance is mapped to grey (0.5)
torch.set_num_threads(os.cpu_count() or 2)


class Eyes:
    def __init__(self, brain):
        self.b = brain
        self.net = NetworkView(flyvis.results_dir / 'flow/0000/000').init_network()
        nodes = self.net.connectome.nodes
        ftype = np.array([t.decode() if isinstance(t, bytes) else str(t) for t in nodes.type[:]])
        fu, fv = np.array(nodes.u[:]), np.array(nodes.v[:])
        self.eye = BoxEye(15, 13)
        col = np.stack([fu + fv / 2, fv * np.sqrt(3) / 2], 1)
        col /= np.abs(col).max()
        P = np.stack([annotation(brain.ids, c) for c in ('pos_x', 'pos_y', 'pos_z')], 1)
        P = np.where(P == '', np.nan, P).astype(float)
        cells, units, eyes = [], [], []
        for k, (side, flip) in enumerate((('left', (1, 1)), ('right', (-1, 1)))):   # the right eye is mirrored
            for s in SUB:
                ix = brain.groups[s][brain.side[brain.groups[s]] == side]
                X = np.nan_to_num(P[ix] - np.nanmean(P[ix], 0))
                _, _, V = np.linalg.svd(X, full_matrices=False)
                c = X @ V[:2].T
                c = c / np.abs(c).max(0) * np.array(flip)
                fcol = np.flatnonzero(ftype == s)
                d = ((c[:, None, :] - col[fcol][None, :, :]) ** 2).sum(-1)
                cells += list(ix)
                units += list(fcol[d.argmin(1)])
                eyes += [k] * len(ix)
        self.cells, self.units, self.eyes = np.array(cells), np.array(units), np.array(eyes)
        self.state = self.net.steady_state(1.0, DT, 2)
        self.rest = self.net.simulate(torch.full((2, 5, 1, self.eye.hexals), 0.5), DT,
                                      initial_state=self.state)[:, -1].numpy()
        self.mean, self.clock, self.slots, self.prev = None, 0.0, None, None
        self.seen = np.zeros((2, 1, 1))

    def step(self, left, right, seconds):
        """Two grey images (0..1, H x W) seen for `seconds`; returns (brain target slots, rates in Hz)."""
        img = np.stack([left, right]).astype(np.float32)
        m = img.mean(axis=(1, 2), keepdims=True)
        self.mean = m if self.mean is None else ADAPT * self.mean + (1 - ADAPT) * m
        self.seen = np.clip(0.5 * img / np.maximum(2 * self.mean, 1e-3) * 2, 0, 1)    # adapted: mean -> 0.5
        self.clock += seconds
        n = int(self.clock / DT)
        self.clock -= n * DT
        if self.slots is None:
            where = {int(t): k for k, t in enumerate(self.b.targets)}
            self.slots = np.array([where[int(c)] for c in self.cells])
        if n == 0:
            return self.slots, np.zeros(len(self.slots))
        hexals = self.eye(torch.tensor(self.seen)[:, None])                         # 2 x 1 x 1 x hexals, once
        prev = hexals if self.prev is None else self.prev
        self.prev = hexals
        w = torch.arange(1, n + 1, dtype=torch.float32).view(1, n, 1, 1) / n
        x = prev + (hexals - prev) * w                                              # smooth motion between pictures
        states = self.net.simulate(x, DT, initial_state=self.state, as_states=True)
        self.state = states[-1]
        act = torch.stack([s.nodes.activity for s in states], 1).mean(1).numpy()        # eyes x units
        drive = (act - self.rest).clip(0)
        return self.slots, np.minimum(MAX_HZ, GAIN * drive[self.eyes, self.units])


def self_check():
    """A dark disc looming, receding, or a bar sweeping, in front of both eyes: which drives escape?"""
    import time
    from fastbrain import FastBrain
    b = FastBrain(seed=9, fix_smell=True)
    b.live_start(SUB)
    eyes = Eyes(b)
    H = W = 64
    yy, xx = np.mgrid[0:H, 0:W]
    c = (H - 1) / 2

    def frame(kind, k, n):
        f = np.full((H, W), 0.6, np.float32)
        if kind == 'loom':
            r = 2 + 28 * (k / (n - 1)) ** 3
            f[(yy - c) ** 2 + (xx - c) ** 2 < r * r] = 0.05
        elif kind == 'recede':
            r = 30 - 28 * (k / (n - 1)) ** (1 / 3)
            f[(yy - c) ** 2 + (xx - c) ** 2 < r * r] = 0.05
        elif kind == 'sweep':
            x0 = -8 + 80 * k / (n - 1)
            f[:, (xx[0] > x0) & (xx[0] < x0 + 8)] = 0.05
        return f

    out = {}
    for kind in ('loom', 'recede', 'sweep'):
        peaks = []
        for _ in range(4):
            b.rest()
            eyes.mean, eyes.prev, eyes.state = None, None, eyes.net.steady_state(1.0, DT, 2)
            best, t_eye, t_brain = 0.0, 0.0, 0.0
            for k in range(-20, 12):                              # 1 s looking at the first frame, then 12 x 50 ms
                f = frame(kind, max(k, 0), 12)
                t0 = time.perf_counter()
                slots, hz = eyes.step(f, f, 0.05)
                t1 = time.perf_counter()
                rates = np.zeros(len(b.targets))
                rates[slots] = hz
                r = b.run(500, rates) / 0.05
                t_eye, t_brain = t_eye + t1 - t0, t_brain + time.perf_counter() - t1
                if k >= 0:
                    best = max(best, b.type_rate(r, 'DNp01'))
            peaks.append(best)
        out[kind] = np.mean(peaks)
        print(f'{kind:7s} escape neuron peak {out[kind]:5.0f} Hz   (eye model {t_eye / 32 * 1000:.0f} ms, brain {t_brain / 32 * 1000:.0f} ms per 50 ms step)')
    ok = out['loom'] > out['recede'] and out['loom'] > out['sweep']
    print('looming drives the escape neuron hardest' if ok else
          'NOT SELECTIVE YET: with the approximate column mapping, receding and sweeping objects drive escape '
          'as much as or more than looming ones')


if __name__ == '__main__':
    self_check()
