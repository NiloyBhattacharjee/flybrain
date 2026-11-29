"""Reusable whole-brain engine: build the v783 fly brain once, then run many short probes.

A probe wakes some neurons (Poisson drive, like optogenetic activation) and binds others
(all their output synapses set to zero, like optogenetic silencing), runs the brain for a
few hundred ms from rest, and returns every neuron's firing rate.
"""
import numpy as np
import pandas as pd
from brian2 import PoissonGroup, Synapses, Network, ms, Hz, mV, volt

from model import create_model, default_params as P

COMP = './Completeness_783.csv'
CON = './Connectivity_783.parquet'
ANN = './data/annotations/neuron_annotations.tsv'

# FlyWire labels MN9 only as CB0701; the Shiu et al. paper identifies it as MN9.
RENAME = {'CB0701': 'MN9'}


class Brain:
    def __init__(self):
        self.ids = pd.read_csv(COMP, index_col=0).index.to_numpy()
        self.n = len(self.ids)
        ann = pd.read_csv(ANN, sep='\t', dtype={'root_id': 'int64'}, low_memory=False,
                          usecols=['root_id', 'super_class', 'cell_class', 'cell_sub_class', 'cell_type', 'hemibrain_type'])
        ann = ann.drop_duplicates('root_id').set_index('root_id').reindex(self.ids)
        label = ann.cell_type.fillna(ann.hemibrain_type).fillna('unlabeled').replace(RENAME)
        role = ann.cell_sub_class.fillna(ann.cell_class).fillna(ann.super_class).fillna('')
        self.label = label.to_numpy()
        self.role = dict(zip(label, role))                       # type -> role (first wins, types share a role)
        self.klass = dict(zip(label, ann.cell_class.fillna('')))  # type -> cell_class, e.g. 'gustatory'
        self.groups = {t: np.flatnonzero(self.label == t) for t in pd.unique(self.label) if t != 'unlabeled'}

        self.neu, self.syn, self.mon = create_model(COMP, CON, P)
        self.pre = np.array(self.syn.i[:])                       # copies: brian returns live views
        self.post = np.array(self.syn.j[:])
        self.w0 = np.array(self.syn.w[:])                        # volts, sign = excitatory/inhibitory
        self.net = Network(self.neu, self.syn, self.mon)
        self.pos = {}                                            # type -> lowercase lookup
        for t in self.groups:
            self.pos[t.lower()] = t

    def find(self, name):
        """Exact cell-type name, case-insensitive. Returns the canonical name or None."""
        return self.pos.get(name.strip().lower())

    def probe(self, wake=(), bind=(), will=(), ms_run=300, rate=150):
        """wake/bind/will: lists of type names. 'will' is the fly's own senses (also driven)."""
        idx = lambda names: np.unique(np.concatenate([self.groups[t] for t in names])) if names else np.array([], int)
        drive, cut = idx(list(wake) + list(will)), idx(bind)

        # back to rest, then flush spikes still in flight with weights at zero
        # (leftover spikes re-ignite self-sustaining loops in the antennal lobe)
        self.neu.v = P['v_0']
        self.neu.g = 0 * mV
        self.neu.rfc = P['t_rfc']
        self.syn.w[:] = 0 * volt
        self.net.run(2 * P['t_dly'])
        self.neu.v = P['v_0']
        self.neu.g = 0 * mV
        wts = self.w0.copy()
        if len(cut):
            wts[np.isin(self.pre, cut)] = 0
        self.syn.w[:] = wts * volt

        extra = []
        if len(drive):
            stim = PoissonGroup(len(drive), rates=rate * Hz)
            link = Synapses(stim, self.neu, on_pre='v += w_stim', namespace={'w_stim': P['w_syn'] * P['f_poi']})
            link.connect(i=np.arange(len(drive)), j=drive)
            self.neu.rfc[drive] = 0 * ms
            extra = [stim, link]
            self.net.add(*extra)

        start = self.mon.num_spikes
        self.net.run(ms_run * ms)
        spikes = np.asarray(self.mon.i[start:self.mon.num_spikes])
        if extra:
            self.net.remove(*extra)
        return np.bincount(spikes, minlength=self.n) / (ms_run / 1000)

    # ---- live mode (Fly Lab): one continuous brain, senses change between chunks ----
    def live_start(self, types):
        """Wire a Poisson input onto every neuron of `types`; rates are set per chunk by live_step."""
        self._rest()
        self.live_slices, parts, off = {}, [], 0
        for t in types:
            ix = self.groups[t]
            self.live_slices[t] = slice(off, off + len(ix))
            parts.append(ix)
            off += len(ix)
        targets = np.concatenate(parts)
        self.live_stim = PoissonGroup(len(targets), rates=0 * Hz)
        self.live_link = Synapses(self.live_stim, self.neu, on_pre='v += w_stim',
                                  namespace={'w_stim': P['w_syn'] * P['f_poi']})
        self.live_link.connect(i=np.arange(len(targets)), j=targets)
        self.neu.rfc[targets] = 0 * ms
        self.net.add(self.live_stim, self.live_link)

    def live_step(self, rates, ms_run=50):
        """rates: {type: Hz}. Runs the brain on from where it was; returns every neuron's rate in this chunk."""
        r = np.zeros(len(self.live_stim))
        for t, hz in rates.items():
            r[self.live_slices[t]] = hz
        self.live_stim.rates = r * Hz
        start = self.mon.num_spikes
        self.net.run(ms_run * ms)
        spikes = np.asarray(self.mon.i[start:self.mon.num_spikes])
        return np.bincount(spikes, minlength=self.n) / (ms_run / 1000)

    def live_stop(self):
        self.net.remove(self.live_stim, self.live_link)
        self._rest()

    def _rest(self):
        """Every neuron to rest, nothing in flight, full wiring restored."""
        self.neu.v = P['v_0']
        self.neu.g = 0 * mV
        self.neu.rfc = P['t_rfc']
        self.syn.w[:] = 0 * volt
        self.net.run(2 * P['t_dly'])
        self.neu.v = P['v_0']
        self.neu.g = 0 * mV
        self.syn.w[:] = self.w0 * volt

    def type_rate(self, rates, t):
        """Mean rate of the most active neuron of a type (Hz). Max, so one side firing counts."""
        return float(rates[self.groups[t]].max())

    def responders(self, rates, k=12, skip=()):
        """Top cell types by peak rate: [(type, role, peak Hz, n firing / n total)]."""
        firing = np.flatnonzero(rates > 0)
        df = pd.DataFrame({'t': self.label[firing], 'r': rates[firing]})
        df = df[(df.t != 'unlabeled') & ~df.t.isin(skip)]
        g = df.groupby('t').r.agg(['max', 'size']).sort_values('max', ascending=False).head(k)
        return [(t, self.role.get(t, ''), m, f'{int(n)}/{len(self.groups[t])}') for t, (m, n) in g.iterrows()]

    def trace(self, t, k=8):
        """Strongest downstream and upstream partner types by synapse count, with sign."""
        members = self.groups[t]
        out = []
        for mine, other in ((self.pre, self.post), (self.post, self.pre)):
            m = np.isin(mine, members)
            df = pd.DataFrame({'t': self.label[other[m]], 'w': self.w0[m] / float(P['w_syn'])})
            df = df[(df.t != 'unlabeled') & (df.t != t)]
            g = df.groupby('t').w.agg(syn=lambda s: s.abs().sum(), sign='sum').sort_values('syn', ascending=False).head(k)
            out.append([(x, self.role.get(x, ''), int(r.syn), '+' if r.sign >= 0 else '−') for x, r in g.iterrows()])
        return out                                               # [downstream, upstream]

    def positions(self):
        """Front view of every neuron (x right, y down), long side scaled to 1000. Returns (x, y, width/height)."""
        a = (pd.read_csv(ANN, sep='\t', usecols=['root_id', 'pos_x', 'pos_y'], dtype={'root_id': 'int64'})
             .drop_duplicates('root_id').set_index('root_id').reindex(self.ids))
        x, y = a.pos_x.fillna(a.pos_x.median()).to_numpy(), a.pos_y.fillna(a.pos_y.median()).to_numpy()
        span = max(x.max() - x.min(), y.max() - y.min())
        return (x - x.min()) / span * 1000, (y - y.min()) / span * 1000, float((x.max() - x.min()) / (y.max() - y.min()))

    def catalog(self, word=''):
        """Types whose name or role contains `word`: [(type, role, n neurons)]."""
        w = word.lower()
        rows = [(t, self.role.get(t, ''), len(ix)) for t, ix in self.groups.items()
                if w in t.lower() or w in self.role.get(t, '').lower() or w in self.klass.get(t, '').lower()]
        return sorted(rows, key=lambda r: (r[1], r[0]))
