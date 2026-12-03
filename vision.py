"""The fly's eyes. Godot renders what each eye sees in the 3D arena; a connectome-constrained eye model
(flyvis, Lappalainen et al. 2024, Nature) turns the pictures into the graded activity of every optic lobe
cell type, column by column; the columnar output cells (Tm, T2/T3, T4/T5) then drive the matching FlyWire
cells in the whole-brain spiking model, which carries the signal on to the visual projection neurons and the
rest of the brain.

Why two models: the whole-brain model's spiking neurons cannot compute vision (eye cells use graded
voltages and dis-inhibition: a silent cell at rest can't be switched on by removing inhibition), so light
on its photoreceptors stalls at the lamina. flyvis models the optic lobe with graded neurons trained to see
motion; the whole-brain model does everything downstream.

Mapping: FlyWire's column assignment (Matsliah et al. 2024, data/ol_columns.csv) puts each right optic
lobe cell in a column; the column map is laid out and oriented from wiring (column_layout). Left optic lobe
cells have no published columns, so each takes the column of the mirror-image right cell of its type nearest
to it. A cell fires in proportion to how far its flyvis counterpart rises above rest, scaled per type: only
each type's strongest responses spike, up to MAX_HZ.

    python vision.py     # self-check: eye -> brain, looming vs receding vs sweep, and cost per 50 ms
"""
import copy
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
logging.getLogger().setLevel(logging.WARNING)
import torch
import flyvis
from flyvis import NetworkView, Network
from flyvis.datasets.rendering import BoxEye

HERE = os.path.dirname(os.path.abspath(__file__))
SUB = ['T4a', 'T4b', 'T4c', 'T4d', 'T5a', 'T5b', 'T5c', 'T5d']
# the optic lobe's columnar outputs, which the visual projection neurons (LC, LPLC, LT) read. flyvis already
# computes the layers before them (R7/8, L1-5, Mi, C2/3, T1); driving those too would make the spiking model
# re-propagate the same signal through them a second time.
DRIVE = SUB + ['Tm1', 'Tm2', 'Tm3', 'Tm4', 'Tm9', 'Tm20', 'T2', 'T2a', 'T3']
DT = 1 / 50                 # flyvis integration step (s)
MAX_HZ = 60.0               # a type's strongest responses (TOP percentile in calibration) fire at this rate
QUIET, TOP = 99.85, 99.99   # responses below the QUIET percentile stay silent: the eye reports what stands out.
                            # ponytail: sparse on purpose, so eyes + brain keep up with real time on a laptop CPU
TRIALS = int(os.environ.get("TRIALS", 12))
ADAPT = 0.99                # light adaptation (slow, ~5 s): running mean luminance is mapped to grey (0.5)
torch.set_num_threads(2)    # more threads only fight the brain for the CPU
torch.set_grad_enabled(False)
EXTENT = 8                  # eye radius in columns: 217 ommatidia per eye (flyvis trained at 15 = 721; real ~750).
                            # ponytail: the trained weights are per cell type, so a smaller eye runs them unchanged at
                            # 3.5x less cost; each flyvis column then drives ~3.7 FlyWire columns. 15 if CPU allows


def column_types():
    import pandas as pd
    c = pd.read_csv(os.path.join(HERE, 'data', 'ol_columns.csv'))
    return sorted(set(c.iloc[:, 1]))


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

    FlyWire's column assignment says which column each cell is in, not where it is. Layout: each column's
    six most strongly wired partner columns are its neighbours, and classical MDS of hop distances lays the
    796 columns out flat. Orientation: LPLC2 looming detectors collect each motion direction from the side
    of their receptive field that motion moves outward from (Klapoetke et al. 2017), so the rotation or
    reflection that best lines up each LPLC2's per-subtype input offsets with that subtype's preferred
    direction is the true one. Returns (columns x 2, {root_id: column})."""
    import pandas as pd
    from scipy.sparse.csgraph import shortest_path
    c = pd.read_csv(os.path.join(HERE, 'data', 'ol_columns.csv'))
    c.columns = ['root_id', 'type', 'col']
    c = c[c.col != 'not assigned']
    cid = dict(zip(c.root_id, c.col.astype(int) - 1))
    n = max(cid.values()) + 1
    e = pd.read_parquet(os.path.join(HERE, 'Connectivity_783.parquet'),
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
    M = np.zeros((2, 2))
    for _, g in t.groupby('Postsynaptic_ID'):
        w = g.Connectivity.to_numpy(float)
        centre = (X[g.x] * w[:, None]).sum(0) / w.sum()
        for s, h in g.groupby('s'):
            hw = h.Connectivity.to_numpy(float)
            M += hw.sum() * np.outer(dirs[s], (X[h.x] * hw[:, None]).sum(0) / hw.sum() - centre)
    U, _, Vt = np.linalg.svd(M)
    X = (X - X.mean(0)) @ (U @ Vt).T                                        # rotation or reflection
    X *= EXTENT / np.percentile(np.linalg.norm(X, axis=1), 98)             # fill flyvis's eye
    return X, cid


def mapping(brain, net):
    """(brain neuron, flyvis unit, eye) for every optic lobe cell that can be placed: eye 0 = left, 1 = right.
    Cached in data/eye_map_<extent>.npz, it takes ~30 s to work out."""
    cache = os.path.join(HERE, 'data', f'eye_map_{EXTENT}.npz')
    if os.path.exists(cache):
        z = np.load(cache)
        return z['cells'], z['units'], z['eyes']
    from brain import positions3d
    nodes = net.connectome.nodes
    ftype = np.array([t.decode() if isinstance(t, bytes) else str(t) for t in nodes.type[:]])
    fu, fv = np.array(nodes.u[:]), np.array(nodes.v[:])
    col = np.stack([fu + fv / 2, fv * np.sqrt(3) / 2], 1)                   # flyvis hex grid, spacing 1
    X, cid = column_layout(brain, preferred_directions(net, ftype, col))
    pos = positions3d(brain.ids)
    cells, units, eyes = [], [], []
    for s in sorted(set(column_types()) & set(ftype) & set(brain.groups)):
        fcol = np.flatnonzero(ftype == s)
        ix = brain.groups[s]
        right = [i for i in ix[brain.side[ix] == 'right'] if int(brain.ids[i]) in cid]
        unit = {}
        for i in right:
            unit[i] = fcol[((col[fcol] - X[cid[int(brain.ids[i])]]) ** 2).sum(1).argmin()]
            cells.append(i), units.append(unit[i]), eyes.append(1)
        if not unit:
            continue
        rp = pos[list(unit)]
        # ponytail: left cells borrow the column of their mirror-image right twin (soma position); a published left column map would replace this
        for i in ix[brain.side[ix] == 'left']:
            m = pos[i] * [-1, 1, 1]
            k = int(((rp - m) ** 2).sum(1).argmin())
            cells.append(i), units.append(unit[list(unit)[k]]), eyes.append(0)
    cells, units, eyes = np.array(cells), np.array(units), np.array(eyes)
    np.savez(cache, cells=cells, units=units, eyes=eyes)
    return cells, units, eyes


class Eyes:
    def __init__(self, brain):
        view = NetworkView(flyvis.results_dir / 'flow/0000/000')
        self.net = view.init_network()
        if EXTENT != view.dir.config.network.connectome.extent:
            cfg = copy.deepcopy(view.dir.config.network)
            cfg.connectome.extent = EXTENT
            small = Network(**cfg)
            small.load_state_dict(self.net.state_dict())
            self.net = small
        self.eye = BoxEye(EXTENT, 13)
        cells, units, eyes = mapping(brain, self.net)
        keep = np.isin(brain.label[cells].astype(str), DRIVE)
        self.cells, self.units, self.eyes = cells[keep], units[keep], eyes[keep]
        self.types = sorted(set(str(brain.label[i]) for i in self.cells))
        self.state0 = self.net.steady_state(1.0, DT, 2)
        self.rest = self.net.simulate(torch.full((2, 5, 1, self.eye.hexals), 0.5), DT,
                                      initial_state=self.state0)[:, -1].numpy()
        self.lo, self.gain = self.calibrate(brain)
        self.reset()

    def reset(self):
        self.mean, self.clock, self.prev, self.state = None, 0.0, None, self.state0

    def calibrate(self, brain):
        """Per-cell threshold and gain from each type's responses to a textured scene drifting past the eyes."""
        rng = np.random.default_rng(0)
        tex = np.repeat(np.repeat(rng.random((16, 48)), 8, 0), 8, 1).astype(np.float32)
        frames = [np.roll(tex, 3 * k, 1)[:, :128] for k in range(60)]
        self.reset()
        acts = []
        for f in frames:
            acts.append(self._run(np.stack([f, f]), 1))
        a = np.stack(acts[10:])                                                     # frames x eyes x units
        drive = (a - self.rest[None]).clip(0)[:, self.eyes, self.units]             # frames x cells
        label = np.array([str(brain.label[i]) for i in self.cells])
        lo, gain = np.zeros(len(self.cells)), np.zeros(len(self.cells))
        for t in self.types:
            m = label == t
            a, z = np.percentile(drive[:, m], [QUIET, TOP])
            lo[m], gain[m] = a, MAX_HZ / max(z - a, 1e-4)
        self.reset()
        return lo, gain

    def _run(self, img, n):
        """Feed pictures (2 x H x W) for n flyvis steps, easing in from the last picture. Mean activity per unit."""
        hexals = self.eye(torch.tensor(img)[:, None])                                 # 2 x 1 x 1 x hexals
        prev = hexals if self.prev is None else self.prev
        self.prev = hexals
        w = torch.arange(1, n + 1, dtype=torch.float32).view(1, n, 1, 1) / n
        states = self.net.simulate(prev + (hexals - prev) * w, DT, initial_state=self.state, as_states=True)
        self.state = states[-1]
        return torch.stack([s.nodes.activity for s in states], 1).mean(1).numpy()     # eyes x units

    def step(self, left, right, seconds):
        """Two grey images (0..1, H x W) seen for `seconds`. Returns firing rates (Hz) for self.cells."""
        img = np.stack([left[:, ::-1], right]).astype(np.float32)                    # left eye mirrored: both look out the same way
        m = img.mean(axis=(1, 2), keepdims=True)
        self.mean = m if self.mean is None else ADAPT * self.mean + (1 - ADAPT) * m
        img = np.clip(0.5 * img / np.maximum(self.mean, 1e-3), 0, 1)                 # adapted: mean -> 0.5
        self.clock += seconds
        n = int(self.clock / DT)
        self.clock -= n * DT
        if n == 0:
            return None
        act = self._run(img, n)
        drive = (act - self.rest).clip(0)[self.eyes, self.units]
        return np.clip(self.gain * (drive - self.lo), 0, MAX_HZ)


def self_check():
    """A dark disc looming, receding, or a bar sweeping, in front of both eyes: which drives escape?"""
    import time
    from fastbrain import FastBrain
    b = FastBrain(seed=9, fix_smell=True)
    t0 = time.perf_counter()
    eyes = Eyes(b)
    print(f'eyes ready in {time.perf_counter() - t0:.0f} s: {len(eyes.cells)} cells of {len(eyes.types)} types '
          f'({(eyes.eyes == 0).sum()} left, {(eyes.eyes == 1).sum()} right)')
    b.live_start(eyes.types + ['LPLC2'])
    slot = {int(t): k for k, t in enumerate(b.targets)}
    slots = np.array([slot[int(c)] for c in eyes.cells])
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

    out, seen = {}, {}
    for kind in ('loom', 'recede', 'sweep'):
        peaks, lp, opt = [], [], []
        t_eye = t_brain = 0.0
        for _ in range(TRIALS):
            b.rest()
            eyes.reset()
            best = lpk = 0.0
            for k in range(-20, 12):                              # 1 s looking at the first frame, then 12 x 50 ms
                f = frame(kind, max(k, 0), 12)
                t1 = time.perf_counter()
                hz = eyes.step(f, f, 0.05)
                t2 = time.perf_counter()
                rates = np.zeros(len(b.targets))
                if hz is not None:
                    rates[slots] = hz
                r = b.run(500, rates) / 0.05
                t_eye, t_brain = t_eye + t2 - t1, t_brain + time.perf_counter() - t2
                if k >= 0:
                    best = max(best, b.type_rate(r, 'DNp01'))
                    lpk = max(lpk, r[b.groups['LPLC2']].mean())
                    opt.append((r[eyes.cells] > 0).mean())
            peaks.append(best)
            lp.append(lpk)
        out[kind], seen[kind] = np.mean(peaks), np.mean(opt)
        steps = TRIALS * 32
        print(f'{kind:7s} escape neuron peak {out[kind]:5.0f} Hz ({np.count_nonzero(peaks)}/{TRIALS} fired), '
              f'LPLC2 peak {np.mean(lp):5.1f} Hz, optic cells firing {100 * np.mean(opt):4.1f}%   '
              f'(eyes {t_eye / steps * 1000:.0f} ms, brain {t_brain / steps * 1000:.0f} ms per 50 ms)')
    assert max(seen.values()) > 0.01 and min(seen.values()) > 0, 'the optic lobes should fire when the eyes see something'
    print('looming drives the escape neuron hardest' if out['loom'] > max(out['recede'], out['sweep']) else
          'not selective: receding or sweeping objects drive escape as much as looming ones')


if __name__ == '__main__':
    self_check()
