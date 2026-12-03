"""The same whole-brain model as brain.Brain, simulated only where something is happening.

Same equations, parameters, wiring, 0.1 ms time step, 1.8 ms synaptic delay, refractory period
and Poisson drive as the Brian2 model (model.py, Shiu et al. 2024), and the same order of
operations inside each step: update -> threshold -> deliver -> reset. The difference: a neuron at
rest stays exactly at rest until a spike reaches it, so only neurons that are away from rest are
updated. Neurons that provably can't reach threshold sleep and are fast-forwarded exactly when
input arrives; the step loop is compiled with numba.

python fastbrain.py   compares it with the Brian2 model on the same stimuli
"""
import ctypes
import math
import os

import numpy as np
import pandas as pd
try:
    from numba import njit
    _jit = njit(cache=True, nogil=True)        # nogil: the eye model runs in a thread alongside
except ImportError:                             # Android: no numba, the step loop is fastcore.c
    njit = None
    _jit = lambda f: f

from brain import Atlas, CON, ANN

CON_NPZ = './data/con783.npz'                    # the connectome as numpy arrays, for phones without pyarrow
DT = 0.1                                        # ms, Brian2's default clock
TAU_M, TAU_S = 20.0, 5.0                         # membrane and synaptic time constants, ms
V_TH = 7.0                                       # threshold above rest, mV (v_th - v_0)
W_SYN = 0.275                                    # mV per synapse
W_STIM = W_SYN * 250                             # Poisson input kick, mV (f_poi = 250)
DELAY = round(1.8 / DT)                          # synaptic delay in steps
REFRACTORY = round(2.2 / DT)                     # steps

EM, EG = math.exp(-DT / TAU_M), math.exp(-DT / TAU_S)
K = TAU_S / (TAU_S - TAU_M) * (EG - EM)          # exact solution of dv/dt=(v0-v+g)/tm, dg/dt=-g/ts
_T_PEAK = math.log(TAU_M / TAU_S) * TAU_M * TAU_S / (TAU_M - TAU_S)
_KT = 1 << 15                                    # fast-forward lookup tables: e^(-k dt/tau) for k steps
EMK = EM ** np.arange(_KT)
EGK = EG ** np.arange(_KT)
KMAX = 1.001 * (math.exp(-_T_PEAK / TAU_M) - math.exp(-_T_PEAK / TAU_S)) * TAU_S / (TAU_M - TAU_S)  # peak rise per mV of g


@_jit
def _seed(seed):
    np.random.seed(seed)


@_jit
def _advance(i, n, u, g, a, ea, tau_a, last, rfc, tupd):
    """Bring a sleeping neuron's state forward through step n with the exact solution (no input arrived
    while it slept, so this equals stepping it every 0.1 ms). Refractory steps stay frozen, as in Brian2."""
    start = tupd[i]
    if last[i] + rfc[i] > start:
        start = last[i] + rfc[i]
    k = n + 1 - start
    if k > 0 and (u[i] != 0.0 or g[i] != 0.0 or a[i] != 0.0):
        if k < EMK.shape[0]:
            em = EMK[k]
            eg = EGK[k]
        else:
            em = EM ** k
            eg = EG ** k
        ui = u[i] * em + g[i] * (TAU_S / (TAU_S - TAU_M) * (eg - em))
        if a[i] != 0.0:
            eak = ea ** k
            ui -= a[i] * (tau_a / (tau_a - TAU_M)) * (eak - em)
            a[i] = a[i] * eak
        u[i] = ui
        g[i] = g[i] * eg
    tupd[i] = n + 1


@_jit
def _simulate(steps, step0, u, g, a, ea, ka, tau_a, ainc, last, rfc, tupd, ptr, post, w, gain, targets, p, A, na, active,
              ring, ring_len, spk, counts):
    """The whole step loop, compiled. Same order as Brian2: update -> threshold -> deliver -> reset.

    Lazy updating: a neuron is stepped every 0.1 ms only while it could still reach threshold
    (u + KMAX*g >= threshold: KMAX is the largest rise its current input can ever cause). Otherwise it
    sleeps, and is fast-forwarded with the exact solution the moment input reaches it."""
    for s in range(steps):
        n = step0 + s
        slot = n % DELAY
        ns = 0
        m = 0
        for k in range(na):                                   # step the neurons that could fire
            i = A[k]
            if n - last[i] >= rfc[i]:
                gi = g[i]
                u[i] = u[i] * EM + gi * K - a[i] * ka         # a: fatigue brake (0 in the published model)
                g[i] = gi * EG
                a[i] = a[i] * ea
                if u[i] > V_TH:
                    spk[ns] = i
                    ns += 1
                    A[m] = i
                    m += 1
                    continue
            if u[i] + KMAX * max(g[i], 0.0) >= V_TH - 1e-6:
                A[m] = i
                m += 1
            else:                                             # can't fire without new input: sleep
                active[i] = False
                tupd[i] = n + 1
        na = m
        for k in range(targets.shape[0]):                      # Poisson drive lands this step
            if p[k] > 0.0 and np.random.random() < p[k]:
                i = targets[k]
                if not active[i]:
                    _advance(i, n, u, g, a, ea, tau_a, last, rfc, tupd)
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
                    if not active[i]:
                        _advance(i, n, u, g, a, ea, tau_a, last, rfc, tupd)
                    x = w[q]
                    g[i] += x * (gain[0] if x > 0.0 else gain[1])
                    if not active[i] and u[i] + KMAX * max(g[i], 0.0) >= V_TH - 1e-6:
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
            a[i] += ainc
            counts[i] += 1
    return na


def _c_kernel():
    """_seed and _simulate from fastcore.c through ctypes, for when numba isn't there (Android)."""
    lib = ctypes.CDLL(os.environ.get('FASTCORE_LIB', 'libfastcore.so'))
    I, D, V = ctypes.c_int64, ctypes.c_double, ctypes.c_void_p

    def arr(x, dt):                                   # a wrong dtype or a strided view would corrupt memory
        assert x.dtype == dt and x.flags.c_contiguous, (x.dtype, dt)
        return x.ctypes.data

    lib.fc_init.argtypes = [D] * 8 + [I, V, V, I]
    lib.fc_init(EM, EG, K, V_TH, W_STIM, KMAX, TAU_S, TAU_M, DELAY, arr(EMK, np.float64), arr(EGK, np.float64), len(EMK))
    lib.fc_seed.argtypes = [I]
    lib.fc_simulate.restype = I
    lib.fc_simulate.argtypes = [I, I, V, V, V, D, D, D, D, V, V, V, V, V, V, V, V, I, V, V, I, V, V, I, V, V, V]

    def simulate(steps, step0, u, g, a, ea, ka, tau_a, ainc, last, rfc, tupd, ptr, post, w, gain, targets, p, A, na,
                 active, ring, ring_len, spk, counts):
        f, i = np.float64, np.int64
        return lib.fc_simulate(steps, step0, arr(u, f), arr(g, f), arr(a, f), ea, ka, tau_a, ainc, arr(last, i),
                               arr(rfc, i), arr(tupd, i), arr(ptr, i), arr(post, np.int32), arr(w, f), arr(gain, f),
                               arr(targets, i), len(targets), arr(p, f), arr(A, i), na, arr(active, np.bool_),
                               arr(ring, i), ring.shape[1], arr(ring_len, i), arr(spk, i), arr(counts, i))
    return lib.fc_seed, simulate


if njit is None:
    _seed, _simulate = _c_kernel()


class FastBrain(Atlas):
    def __init__(self, seed=None, fatigue_mv=0.0, fatigue_ms=200.0, fix_smell=False):
        """fatigue_mv: spike-frequency adaptation, the brake each spike adds (mV), fading with
        time constant fatigue_ms. 0 = the published model exactly.
        fix_smell: re-sign antennal-lobe local neurons whose predicted transmitter is a monoamine
        (serotonin, dopamine, octopamine; low-confidence predictions) as GABA, which is what most of
        these cells are. In the published signs they flood the antennal lobe on any odor input."""
        super().__init__()
        self.set_fatigue(fatigue_mv, fatigue_ms)
        self.fix_smell = fix_smell
        if os.path.exists(CON_NPZ):                                     # phone build: see save_npz
            d = np.load(CON_NPZ)
            self.post, self.ptr = d['post'], d['ptr']
            self.w0 = d['w'].astype(np.float64) * W_SYN
        else:
            con = pd.read_parquet(CON, columns=['Presynaptic_Index', 'Postsynaptic_Index', 'Excitatory x Connectivity'])
            pre = con['Presynaptic_Index'].to_numpy()
            order = np.argsort(pre, kind='stable')
            self.post = con['Postsynaptic_Index'].to_numpy()[order].astype(np.int32)
            self.w0 = (con['Excitatory x Connectivity'].to_numpy()[order] * W_SYN).astype(np.float64)
            self.ptr = np.searchsorted(pre[order], np.arange(self.n + 1)).astype(np.int64)
        if fix_smell:
            self._fix_smell_signs()
        self.w = self.w0
        if seed is not None:
            _seed(seed)
        self.rfc = np.full(self.n, REFRACTORY, np.int64)
        self.targets = np.array([], np.int64)
        self.rest()

    # ---- state
    def _fix_smell_signs(self):
        ann = (pd.read_csv(ANN, sep='\t', usecols=['root_id', 'cell_class', 'top_nt'], dtype={'root_id': 'int64'})
               .drop_duplicates('root_id').set_index('root_id').reindex(self.ids))
        bad = ((ann.cell_class == 'ALLN') & ann.top_nt.isin(['dopamine', 'serotonin', 'octopamine'])).to_numpy()
        self.resigned = np.flatnonzero(bad)
        for i in self.resigned:
            self.w0[self.ptr[i]:self.ptr[i + 1]] = -np.abs(self.w0[self.ptr[i]:self.ptr[i + 1]])

    def set_fatigue(self, mv, ms=200.0):
        self.ainc = float(mv)
        self.tau_a = float(ms)
        self.ea = math.exp(-DT / ms)
        self.ka = ms / (ms - TAU_M) * (self.ea - EM)   # exact: brake a decays with tau ms, acts like -g

    def rest(self):
        self.a = np.zeros(self.n)                # fatigue brake, mV
        self.u = np.zeros(self.n)                # v - v_rest, mV
        self.g = np.zeros(self.n)                # synaptic input, mV
        self.last = np.full(self.n, -10 ** 9, np.int64)
        self.tupd = np.zeros(self.n, np.int64)   # sleeping neurons: state is valid up to this step
        self.active = np.zeros(self.n, np.bool_)
        self.A = np.zeros(self.n, np.int64)      # neurons away from rest: A[:na]
        self.na = 0
        self.ring = np.zeros((DELAY, self.n), np.int64)
        self.ring_len = np.zeros(DELAY, np.int64)
        self.spk = np.zeros(self.n, np.int64)
        self.step_n = 0
        self.gain = np.ones(2)          # excitatory, inhibitory synapse multipliers (drugs change these)
        self.input_gain = 1.0           # sensory drive multiplier

    def run(self, steps, rates=None):
        """Advance `steps` of 0.1 ms. rates: per-target Hz (aligned with self.targets). Returns spike counts."""
        counts = np.zeros(self.n, np.int64)
        p = np.zeros(len(self.targets)) if rates is None else np.asarray(rates, float) * DT / 1000 * self.input_gain
        on = np.flatnonzero(p > 0)                                   # only driven inputs: 45,000 eye cells are mostly quiet
        self.na = _simulate(steps, self.step_n, self.u, self.g, self.a, self.ea, self.ka, self.tau_a, self.ainc, self.last, self.rfc, self.tupd, self.ptr, self.post, self.w, self.gain,
                            self.targets[on], p[on], self.A, self.na, self.active, self.ring, self.ring_len, self.spk, counts)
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
        learned = self.w
        self.w = self.w0
        if bind:
            self.w = self.w0.copy()
            for i in np.concatenate([self.groups[t] for t in bind]):
                self.w[self.ptr[i]:self.ptr[i + 1]] = 0
        counts = self.run(round(ms_run / DT), np.full(len(self.targets), float(rate)))
        self.w = learned
        return counts / (ms_run / 1000)

    # ---- learning in the mushroom body
    def enable_learning(self, odors, rate=0.08, recovery=2e-4, floor=0.1, extinction=0.01):
        """Dopamine-gated plasticity at Kenyon cell -> mushroom body output neuron (KC->MBON) synapses.

        Each MBON is labelled by the dopamine neurons wired onto it in the connectome: mostly
        punishment cells (PPL1) -> it promotes approach; mostly reward cells (PAM) -> it promotes
        avoidance. A teaching signal depresses the KC->MBON synapses of KCs active at that moment, in
        compartments of the matching dopamine type (the textbook rule). odors: {name: ORN types};
        their KC patterns are measured once so each odor's learned value can be read out."""
        pre_of = np.repeat(np.arange(self.n), np.diff(self.ptr))
        is_kc, is_mbon = np.zeros(self.n, bool), np.zeros(self.n, bool)
        pam, ppl = np.zeros(self.n, bool), np.zeros(self.n, bool)
        for t, ix in self.groups.items():
            is_kc[ix] |= t.startswith('KC')
            is_mbon[ix] |= t.startswith('MBON')
            pam[ix] |= t.startswith('PAM')
            ppl[ix] |= t.startswith('PPL1')
        dan_in = lambda src: np.bincount(self.post[src[pre_of] & is_mbon[self.post]],
                                          weights=np.abs(self.w0[src[pre_of] & is_mbon[self.post]]), minlength=self.n)
        rew, pun = dan_in(pam), dan_in(ppl)
        tot = rew + pun
        self.rew_gain = np.where(tot > 0, rew / np.maximum(tot, 1e-9), 0.0)
        self.pun_gain = np.where(tot > 0, pun / np.maximum(tot, 1e-9), 0.0)
        self.mbon_sign = np.where(self.pun_gain > self.rew_gain, -1.0, 1.0)   # -1 approach MBON, +1 avoid MBON
        self.mbon_sign[tot == 0] = 0.0
        self.ls = np.flatnonzero(is_kc[pre_of] & is_mbon[self.post] & (tot[self.post] > 0))
        self.ls_pre, self.ls_post = pre_of[self.ls], self.post[self.ls].astype(np.int64)
        self.w = self.w0.copy()
        self.learn_rate, self.recovery, self.floor, self.extinction = rate, recovery, floor, extinction
        self.is_kc, self.is_mbon = is_kc, is_mbon
        self.odor_kc = {}
        for name, types in odors.items():
            types = [t for t in types if t in self.groups]
            on = np.mean([(self.probe(wake=types, rate=80) > 0) for _ in range(3)], axis=0) >= 0.5
            self.odor_kc[name] = on & is_kc
        self.rest()
        return {'approach_mbons': int((self.mbon_sign < 0).sum()), 'avoid_mbons': int((self.mbon_sign > 0).sum()),
                'kc_mbon_synapses': len(self.ls), 'odor_kcs': {k: int(v.sum()) for k, v in self.odor_kc.items()}}

    def learn(self, kc_spiked, reward, punish):
        """Teaching signal for one chunk: depress KC->MBON synapses from KCs that just spiked."""
        ls = self.ls
        w0 = self.w0[ls]
        self.w[ls] += (w0 - self.w[ls]) * self.recovery                          # memories slowly fade
        if not (reward or punish):
            on = kc_spiked[self.ls_pre]                                          # smelled with nothing following:
            if on.any():                                                         # extinction undoes part of the memory
                idx = ls[on]
                self.w[idx] += (w0[on] - self.w[idx]) * self.extinction
        else:
            on = kc_spiked[self.ls_pre]
            if on.any():
                post = self.ls_post[on]
                cut = self.learn_rate * (reward * self.rew_gain[post] + punish * self.pun_gain[post])
                idx = ls[on]
                self.w[idx] = np.maximum(self.w[idx] * (1 - cut), w0[on] * self.floor)
        if getattr(self, 'muted', None):                                         # silenced cells stay silent
            self.w[ls[self.muted_mask()[self.ls_pre]]] = 0.0

    def odor_values(self):
        """What each odor has come to mean: -1 (learned bad) .. +1 (learned good), 0 = no memory."""
        ls, out = self.ls, {}
        change = (self.w0[ls] - self.w[ls]) / np.maximum(self.w0[ls], 1e-9)     # depression 0..1
        alive = ~self.muted_mask()[self.ls_pre]                                  # silenced synapses hold no memory
        for name, kcs in self.odor_kc.items():
            on = kcs[self.ls_pre] & alive
            if not on.any():
                out[name] = 0.0
                continue
            sign = self.mbon_sign[self.ls_post[on]]
            out[name] = float(np.clip(2.5 * (change[on] * sign).sum() / max(1, on.sum()), -1, 1))
        return out

    def muted_mask(self):
        m = np.zeros(self.n, bool)
        m[list(getattr(self, 'muted', {}))] = True
        return m

    def forget(self):
        self.w = self.w0.copy()
        for i in getattr(self, 'muted', {}):                          # silenced neurons stay silent
            self.w[self.ptr[i]:self.ptr[i + 1]] = 0.0

    def silence_idx(self, neurons, on=True):
        """Silence (or release) individual neurons: they can't fire and their outputs carry nothing."""
        if self.w is self.w0:
            self.w = self.w0.copy()
        if not hasattr(self, 'muted'):
            self.muted = {}
        for i in neurons:
            i = int(i)
            sl = slice(self.ptr[i], self.ptr[i + 1])
            if on and i not in self.muted:
                self.muted[i] = (self.w[sl].copy(), self.rfc[i])
                self.w[sl] = 0.0
                self.rfc[i] = 10 ** 12
                self.last[i] = self.step_n
            elif not on and i in self.muted:
                self.w[sl], self.rfc[i] = self.muted.pop(i)
                self.last[i] = -10 ** 9

    def silence(self, types, on=True):
        """Optogenetic silencing: these neurons can't fire and their output synapses carry nothing."""
        if self.w is self.w0:
            self.w = self.w0.copy()
        if not hasattr(self, 'muted'):
            self.muted = {}
        for t in types:
            for i in self.groups[t]:
                sl = slice(self.ptr[i], self.ptr[i + 1])
                if on and i not in self.muted:
                    self.muted[i] = (self.w[sl].copy(), self.rfc[i])
                    self.w[sl] = 0.0
                    self.rfc[i] = 10 ** 12                     # held silent: it can't fire at all
                    self.last[i] = self.step_n
                elif not on and i in self.muted:
                    self.w[sl], self.rfc[i] = self.muted.pop(i)
                    self.last[i] = -10 ** 9

    def live_start(self, types):
        """Wire Poisson input onto these types. Each type can be driven whole ('LB3c') or one side
        at a time ('LB3c@left', 'LB3c@right'): left and right antennae, eyes and legs are separate."""
        self.rest()
        self.live_types = [t for t in dict.fromkeys(types) if t in self.groups]
        self.slices, parts, off = {}, [], 0
        for t in self.live_types:
            ix = self.groups[t]
            left, right = ix[self.side[ix] == 'left'], ix[self.side[ix] == 'right']
            rest = ix[(self.side[ix] != 'left') & (self.side[ix] != 'right')]
            self.slices[t] = slice(off, off + len(ix))
            self.slices[t + '@left'] = slice(off, off + len(left))
            self.slices[t + '@right'] = slice(off + len(left), off + len(left) + len(right))
            parts.append(np.concatenate([left, right, rest]))
            off += len(ix)
        self.rfc[:] = REFRACTORY
        self.targets = np.concatenate(parts).astype(np.int64) if parts else np.array([], np.int64)
        self.rfc[self.targets] = 0

    def live_step(self, rates, ms_run=50, reward=0.0, punish=0.0, extra=None):
        """rates: {type: Hz}. extra: (target slots, Hz) for single neurons, e.g. eye cells column by column."""
        r = np.zeros(len(self.targets))
        for t, hz in rates.items():
            if t in self.slices:                                         # inputs this brain isn't wired for are ignored
                r[self.slices[t]] = hz
        if extra is not None:
            r[extra[0]] = extra[1]
        counts = self.run(round(ms_run / DT), r)
        if hasattr(self, 'ls'):
            self.learn(counts > 0, reward, punish)
        return counts / (ms_run / 1000)

    def live_stop(self):
        self.rest()
        self._drive([])


def save_npz():
    """Write CON_NPZ, the connectome as numpy arrays, for the phone build (no pyarrow on Android)."""
    b = FastBrain()
    np.savez(CON_NPZ, post=b.post, ptr=b.ptr, w=np.rint(b.w0 / W_SYN).astype(np.int32))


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
