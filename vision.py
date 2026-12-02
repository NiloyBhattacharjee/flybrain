"""Real vision: the fly's eyes render the 3D arena, a connectome-constrained eye model (flyvis,
Lappalainen et al. 2024, Nature) turns the pictures into motion-detector (T4/T5) activity, and that
activity drives the same T4/T5 neurons in the whole-brain spiking model, which carries it on to the
looming detectors (LPLC2, LC4) and the escape neuron.

Why two models: the whole-brain model's spiking neurons cannot compute visual motion (eye cells use
graded voltages and precise delays), so light on its photoreceptors stops at the first relay layer.
flyvis models the optic lobe with graded neurons trained to see motion; the whole-brain model does
everything downstream.

Status: experimental, right eye only, not used by the game. T4/T5 cells are placed on the eye using
FlyWire's real column assignments (Matsliah et al. 2024; see column_layout). With that, LPLC2's wiring
agrees with the fitted eye orientation (mean cos 0.80), and the escape neuron fires on 9/12 looming
trials vs 3/12 receding and 6/12 sweeping. But that is about one spike per trial, and the LPLC2
population itself responds more to receding than looming, so the escape preference is not yet clearly
coming through the looming detectors. Runs about 3x slower than real time.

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


SUB = ['T4a', 'T4b', 'T4c', 'T4d', 'T5a', 'T5b', 'T5c', 'T5d']
DT = 1 / 50                 # flyvis integration step (s)
GAIN, MAX_HZ = 200.0, 250.0  # T4/T5 activity above rest -> firing rate of the matching FlyWire cells
TRIALS = 12
ADAPT = 0.99                # light adaptation (slow, ~5 s): running mean luminance is mapped to grey (0.5)
torch.set_num_threads(os.cpu_count() or 2)


def preferred_directions(net, ftype, col):
    """Each T4/T5 subtype's preferred motion direction in flyvis's hex frame: the central column's peak
    response to ON (T4) or OFF (T5) edges sweeping across the eye in 12 directions at 13 columns/s."""
    p = col[ftype == 'R1']
    th = np.arange(12) * np.pi / 6
    e = np.stack([np.cos(th), np.sin(th)], 1)
    front = (np.arange(-25, 100) * DT * 13 - 16)[None, :, None]                  # edge position over time
    behind = (p @ e.T).T[:, None, :] < front                                      # 12 dirs x frames x hexals
    centre = (col == 0).all(1)
    out = {}
    for level, subs in ((1.0, SUB[:4]), (0.0, SUB[4:])):
        x = np.where(behind, level, 0.5)[:, :, None].astype(np.float32)
        act = net.simulate(torch.tensor(x), DT, initial_state=net.steady_state(1.0, DT, 12)).numpy()
        for s in subs:
            r = act[:, 25:, (ftype == s) & centre][..., 0].max(1)
            v = (r - r.min()) @ e
            out[s] = v / np.linalg.norm(v)
    return out


def column_layout(brain, dirs):
    """Where every right optic lobe column sits in flyvis's hex frame.

    FlyWire's column assignment (Matsliah et al. 2024, data/ol_columns.csv from codex.flywire.ai's visual
    columns challenge) says which column each cell is in, not where it is. Layout: each column's six most
    strongly wired partner columns are its neighbours, and classical MDS of hop distances lays the 796
    columns out flat. Orientation: LPLC2 looming detectors collect each motion direction from the side of
    their receptive field that motion moves outward from (Klapoetke et al. 2017), so the rotation/reflection
    that best lines up each LPLC2's per-subtype input offsets with that subtype's preferred direction is the
    true one. Fit from wiring only, never from the looming test. Returns (columns x 2, {root_id: column})."""
    import pandas as pd
    from scipy.sparse.csgraph import shortest_path
    c = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'ol_columns.csv'))
    c.columns = ['root_id', 'type', 'col']
    c = c[c.col != 'not assigned']
    cid = dict(zip(c.root_id, c.col.astype(int) - 1))
    n = max(cid.values()) + 1
    e = pd.read_parquet(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Connectivity_783.parquet'),
                        columns=['Presynaptic_ID', 'Postsynaptic_ID', 'Connectivity'])
    ol = e[e.Presynaptic_ID.isin(cid) & e.Postsynaptic_ID.isin(cid)]
    i, j = ol.Presynaptic_ID.map(cid).to_numpy(), ol.Postsynaptic_ID.map(cid).to_numpy()
    W = np.zeros((n, n))
    np.add.at(W, (i, j), ol.Connectivity.to_numpy(float))
    W = W + W.T
    np.fill_diagonal(W, 0)
    A = np.zeros((n, n))
    A[np.arange(n)[:, None], np.argsort(-W, 1)[:, :6]] = 1
    D = shortest_path(np.maximum(A, A.T), unweighted=True, directed=False)
    J = np.eye(n) - 1 / n
    val, vec = np.linalg.eigh(-J @ (D ** 2) @ J / 2)
    X = vec[:, -2:] * np.sqrt(val[-2:])

    lplc2 = set(int(r) for r in brain.ids[brain.groups['LPLC2']])
    typ = dict(zip(c.root_id, c.type))
    t = e[e.Postsynaptic_ID.isin(lplc2) & e.Presynaptic_ID.isin(cid)]
    t = t.assign(s=t.Presynaptic_ID.map(typ), x=t.Presynaptic_ID.map(cid))
    t = t[t.s.isin(SUB)]
    M, agree = np.zeros((2, 2)), []
    for _, g in t.groupby('Postsynaptic_ID'):
        w = g.Connectivity.to_numpy(float)
        centre = (X[g.x] * w[:, None]).sum(0) / w.sum()
        for s, h in g.groupby('s'):
            hw = h.Connectivity.to_numpy(float)
            o = (X[h.x] * hw[:, None]).sum(0) / hw.sum() - centre
            M += hw.sum() * np.outer(dirs[s], o)
            agree.append((hw.sum(), s, o))
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt                                                              # rotation or reflection
    X = (X - X.mean(0)) @ R.T
    nn = np.sort(((X[:, None] - X[None]) ** 2).sum(-1), 1)[:, 1]
    X /= np.median(np.sqrt(nn))                                             # column spacing -> 1, like flyvis
    w = np.array([a[0] for a in agree])
    cos = np.array([dirs[s] @ (R @ o) / max(np.linalg.norm(o), 1e-9) for _, s, o in agree])
    print(f'column map: {n} columns, LPLC2 input directions agree with the fitted orientation, '
          f'mean cos {np.average(cos, weights=w):.2f} (1 = perfect, 0 = random)')
    return X, cid


class Eyes:
    def __init__(self, brain):
        self.b = brain
        self.net = NetworkView(flyvis.results_dir / 'flow/0000/000').init_network()
        nodes = self.net.connectome.nodes
        ftype = np.array([t.decode() if isinstance(t, bytes) else str(t) for t in nodes.type[:]])
        fu, fv = np.array(nodes.u[:]), np.array(nodes.v[:])
        self.eye = BoxEye(15, 13)
        col = np.stack([fu + fv / 2, fv * np.sqrt(3) / 2], 1)           # flyvis hex grid, spacing 1
        self.state = self.net.steady_state(1.0, DT, 2)
        X, cid = column_layout(brain, preferred_directions(self.net, ftype, col))
        cells, units = [], []
        for s in SUB:
            fcol = np.flatnonzero(ftype == s)
            for ix in brain.groups[s][brain.side[brain.groups[s]] == 'right']:
                if cid.get(int(brain.ids[ix])) is None:
                    continue
                d = ((col[fcol] - X[cid[int(brain.ids[ix])]]) ** 2).sum(1)
                if d.min() < 0.75 ** 2:                                     # columns beyond flyvis's 721-hexal eye are left out
                    cells.append(ix)
                    units.append(fcol[d.argmin()])
        # ponytail: right eye only, FlyWire's column map covers only the right optic lobe; mirror it if the left is published
        self.cells, self.units, self.eyes = np.array(cells), np.array(units), np.ones(len(cells), int)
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
        lp = []
        for _ in range(TRIALS):
            b.rest()
            eyes.mean, eyes.prev, eyes.state = None, None, eyes.net.steady_state(1.0, DT, 2)
            best, lpk, t_eye, t_brain = 0.0, 0.0, 0.0, 0.0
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
                    lpk = max(lpk, r[b.groups['LPLC2']].mean())
            peaks.append(best)
            lp.append(lpk)
        out[kind] = np.mean(peaks)
        print(f'{kind:7s} escape neuron peak {out[kind]:5.0f} Hz ({np.count_nonzero(peaks)}/{TRIALS} trials fired), '
              f'LPLC2 mean peak {np.mean(lp):5.1f} Hz   (eye model {t_eye / 32 * 1000:.0f} ms, brain {t_brain / 32 * 1000:.0f} ms per 50 ms step)')
    ok = out['loom'] > out['recede'] and out['loom'] > out['sweep']
    print('looming drives the escape neuron hardest' if ok else
          'NOT SELECTIVE: receding or sweeping objects drive escape as much as or more than looming ones')


if __name__ == '__main__':
    self_check()
