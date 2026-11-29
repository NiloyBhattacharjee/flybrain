"""The same whole-brain model as brain.Brain, simulated only where something is happening.

Same equations, parameters, wiring, 0.1 ms time step, 1.8 ms synaptic delay, refractory period
and Poisson drive as the Brian2 model (model.py, Shiu et al. 2024), and the same order of
operations inside each step: update -> threshold -> deliver -> reset. The difference: a neuron at
rest stays exactly at rest until a spike reaches it, so only neurons that are away from rest are
updated. Usually that is a few hundred of the 138,639; the step loop is compiled with numba.

python fastbrain.py   compares it with the Brian2 model on the same stimuli
"""
import math

import numpy as np
import pandas as pd
from numba import njit

from brain import Atlas, CON
from model import default_params as P

DT = 0.1                                        # ms, Brian2's default clock
MS = lambda q: float(q / P['t_mbr'] * 20)        # brian quantity in ms (t_mbr is 20 ms)
TAU_M, TAU_S = 20.0, 5.0                         # membrane and synaptic time constants, ms
V_TH = 7.0                                       # threshold above rest, mV (v_th - v_0)
W_SYN = 0.275                                    # mV per synapse
W_STIM = W_SYN * 250                             # Poisson input kick, mV (f_poi = 250)
DELAY = round(1.8 / DT)                          # synaptic delay in steps
REFRACTORY = round(2.2 / DT)                     # steps
EPS = 1e-6                                       # mV: closer to rest than this counts as rest

EM, EG = math.exp(-DT / TAU_M), math.exp(-DT / TAU_S)
K = TAU_S / (TAU_S - TAU_M) * (EG - EM)          # exact solution of dv/dt=(v0-v+g)/tm, dg/dt=-g/ts


@njit(cache=True)
def _seed(seed):
    np.random.seed(seed)


@njit(cache=True)
def _simulate(steps, step0, u, g, last, rfc, ptr, post, w, targets, p, A, na, active, ring, ring_len, spk, counts):
    """The whole step loop, compiled. Same order as Brian2: update -> threshold -> deliver -> reset."""
    for s in range(steps):
        n = step0 + s
        slot = n % DELAY
        ns = 0
        for k in range(na):                                   # update neurons away from rest
            i = A[k]
            if n - last[i] >= rfc[i]:
                gi = g[i]
                u[i] = u[i] * EM + gi * K
                g[i] = gi * EG
                if u[i] > V_TH:
                    spk[ns] = i
                    ns += 1
        for k in range(targets.shape[0]):                      # Poisson drive lands this step
            if p[k] > 0.0 and np.random.random() < p[k]:
                i = targets[k]
                u[i] += W_STIM
                if not active[i]:
                    active[i] = True
                    A[na] = i
                    na += 1
        for k in range(ring_len[slot]):                       # spikes from 1.8 ms ago arrive
            j = ring[slot, k]
            for q in range(ptr[j], ptr[j + 1]):
                i = post[q]
                if n - last[i] >= rfc[i]:                     # refractory neurons ignore input (as in Brian2)
                    g[i] += w[q]
                    if not active[i]:
                        active[i] = True
                        A[na] = i
                        na += 1
        for k in range(ns):
            ring[slot, k] = spk[k]
        ring_len[slot] = ns
        for k in range(ns):                                   # reset
            i = spk[k]
            u[i] = 0.0
            g[i] = 0.0
            last[i] = n
            counts[i] += 1
        if n % 10 == 0:                                       # drop neurons back at rest
            m = 0
            for k in range(na):
                i = A[k]
                if abs(u[i]) < EPS and abs(g[i]) < EPS:
                    u[i] = 0.0
                    g[i] = 0.0
                    active[i] = False
                else:
                    A[m] = i
                    m += 1
            na = m
    return na


class FastBrain(Atlas):
    def __init__(self, seed=None):
        super().__init__()
        con = pd.read_parquet(CON, columns=['Presynaptic_Index', 'Postsynaptic_Index', 'Excitatory x Connectivity'])
        pre = con['Presynaptic_Index'].to_numpy()
        order = np.argsort(pre, kind='stable')
        self.post = con['Postsynaptic_Index'].to_numpy()[order].astype(np.int32)
        self.w0 = (con['Excitatory x Connectivity'].to_numpy()[order] * W_SYN).astype(np.float64)
        self.ptr = np.searchsorted(pre[order], np.arange(self.n + 1)).astype(np.int64)
        self.w = self.w0
        if seed is not None:
            _seed(seed)
        self.rfc = np.full(self.n, REFRACTORY, np.int64)
        self.targets = np.array([], np.int64)
        self.rest()

    # ---- state
    def rest(self):
        self.u = np.zeros(self.n)                # v - v_rest, mV
        self.g = np.zeros(self.n)                # synaptic input, mV
        self.last = np.full(self.n, -10 ** 9, np.int64)
        self.active = np.zeros(self.n, np.bool_)
        self.A = np.zeros(self.n, np.int64)      # neurons away from rest: A[:na]
        self.na = 0
        self.ring = np.zeros((DELAY, self.n), np.int64)
        self.ring_len = np.zeros(DELAY, np.int64)
        self.spk = np.zeros(self.n, np.int64)
        self.step_n = 0

    def run(self, steps, rates=None):
        """Advance `steps` of 0.1 ms. rates: per-target Hz (aligned with self.targets). Returns spike counts."""
        counts = np.zeros(self.n, np.int64)
        p = np.zeros(len(self.targets)) if rates is None else np.asarray(rates, float) * DT / 1000
        self.na = _simulate(steps, self.step_n, self.u, self.g, self.last, self.rfc, self.ptr, self.post, self.w,
                            self.targets, p, self.A, self.na, self.active, self.ring, self.ring_len, self.spk, counts)
        self.step_n += steps
        return counts

    # ---- the same interface as brain.Brain
    def _drive(self, types):
        self.rfc[:] = REFRACTORY
        self.targets = np.concatenate([self.groups[t] for t in types]).astype(np.int64) if types else np.array([], np.int64)
        self.rfc[self.targets] = 0                                     # driven neurons have no refractory period

    def probe(self, wake=(), bind=(), will=(), ms_run=300, rate=150):
        self.rest()
        types = list(dict.fromkeys(list(wake) + list(will)))
        self._drive(types)
        self.w = self.w0
        if bind:
            self.w = self.w0.copy()
            for i in np.concatenate([self.groups[t] for t in bind]):
                self.w[self.ptr[i]:self.ptr[i + 1]] = 0
        counts = self.run(round(ms_run / DT), np.full(len(self.targets), float(rate)))
        self.w = self.w0
        return counts / (ms_run / 1000)

    def live_start(self, types):
        self.rest()
        self.live_types = list(types)
        self._drive(self.live_types)
        self.slices, off = {}, 0
        for t in self.live_types:
            self.slices[t] = slice(off, off + len(self.groups[t]))
            off += len(self.groups[t])

    def live_step(self, rates, ms_run=50):
        r = np.zeros(len(self.targets))
        for t, hz in rates.items():
            r[self.slices[t]] = hz
        return self.run(round(ms_run / DT), r) / (ms_run / 1000)

    def live_stop(self):
        self.rest()
        self._drive([])


if __name__ == '__main__':
    import sys
    import time
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    t = time.time()
    fb = FastBrain(seed=1)
    print(f'FastBrain loaded in {time.time() - t:.1f} s')
    from brian2.utils.logger import BrianLogger
    BrianLogger.log_level_error()
    from brain import Brain
    t = time.time()
    bb = Brain()
    print(f'Brian2 brain loaded in {time.time() - t:.1f} s')
    BIT = ['LB1a', 'LB1b', 'LB1c', 'LB1d']
    cases = [('sugar', ['LB3c']), ('salt', ['LB3d']), ('sugar+bitter', ['LB3c'] + BIT), ('bitter', BIT),
             ('looming', ['LPLC2']), ('sugar+looming', ['LB3c', 'LPLC2']), ('low salt (runaway)', ['LB3b'])]
    ok = True
    print(f'{"stimulus":20s} {"":8s} {"MN9 Hz":>8s} {"DNp01 Hz":>9s} {"firing":>7s} {"time":>6s}')
    for name, wake in cases:
        res = {}
        for label, b in (('brian2', bb), ('fast', fb)):
            runs, t = [], time.time()
            for _ in range(3):
                r = b.probe(wake=wake)
                runs.append((b.type_rate(r, 'MN9'), b.type_rate(r, 'DNp01'), int((r > 0).sum())))
            m = np.mean(runs, axis=0)
            res[label] = m
            print(f'{name:20s} {label:8s} {m[0]:8.1f} {m[1]:9.1f} {m[2]:7.0f} {(time.time() - t) / 3:5.2f}s')
        a, f = res['brian2'], res['fast']
        close = all(abs(x - y) <= max(15, 0.25 * max(x, y)) for x, y in zip(a[:2], f[:2])) and abs(a[2] - f[2]) <= max(60, 0.2 * a[2])
        ok &= close
        if not close:
            print('   ^ MISMATCH')
    assert ok, 'fast brain does not match the Brian2 model'
    print('fast brain matches the Brian2 model')
