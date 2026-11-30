"""Whole-brain engine: build the v783 fly brain once, then run short probes or a live stream.

A probe wakes some neurons (Poisson drive, like optogenetic activation) and binds others
(all their output synapses set to zero, like optogenetic silencing), runs the brain for a
few hundred ms from rest, and returns every neuron's firing rate.
"""
import numpy as np
import pandas as pd
try:
    from brian2 import PoissonGroup, Synapses, Network, ms, Hz, mV, volt
    from model import create_model, default_params as P
except ImportError:             # Android: no Brian2; only Atlas and the fast brain are used there
    pass

COMP = './Completeness_783.csv'
CON = './Connectivity_783.parquet'
ANN = './data/annotations/neuron_annotations.tsv'

# FlyWire labels MN9 only as CB0701; the Shiu et al. paper identifies it as MN9.
RENAME = {'CB0701': 'MN9'}


class Atlas:
    """Who every neuron is and where it sits. Cheap: no simulation, no synapses."""

    def __init__(self):
        self.ids = pd.read_csv(COMP, index_col=0).index.to_numpy()
        self.n = len(self.ids)
        ann = pd.read_csv(ANN, sep='\t', dtype={'root_id': 'int64'}, low_memory=False,
                          usecols=['root_id', 'cell_type', 'hemibrain_type', 'side'])
        ann = ann.drop_duplicates('root_id').set_index('root_id').reindex(self.ids)
        label = ann.cell_type.fillna(ann.hemibrain_type).fillna('unlabeled').replace(RENAME)
        self.label = label.to_numpy()
        self.side = ann.side.fillna('').to_numpy()              # 'left' / 'right' / ''
        self.groups = {t: np.flatnonzero(self.label == t) for t in pd.unique(self.label) if t != 'unlabeled'}

    def type_rate(self, rates, t):
        """Mean rate of the most active neuron of a type (Hz). Max, so one side firing counts."""
        return float(rates[self.groups[t]].max())

    def positions(self):
        """Front view of every neuron (x right, y down), long side scaled to 1000. Returns (x, y, width/height)."""
        a = (pd.read_csv(ANN, sep='\t', usecols=['root_id', 'pos_x', 'pos_y'], dtype={'root_id': 'int64'})
             .drop_duplicates('root_id').set_index('root_id').reindex(self.ids))
        x, y = a.pos_x.fillna(a.pos_x.median()).to_numpy(), a.pos_y.fillna(a.pos_y.median()).to_numpy()
        span = max(x.max() - x.min(), y.max() - y.min())
        return (x - x.min()) / span * 1000, (y - y.min()) / span * 1000, float((x.max() - x.min()) / (y.max() - y.min()))


def annotation(ids, column):
    a = (pd.read_csv(ANN, sep='\t', usecols=['root_id', column], dtype={'root_id': 'int64'})
         .drop_duplicates('root_id').set_index('root_id').reindex(ids))
    return a[column].fillna('').to_numpy()


def super_classes(ids):
    """FlyWire super class of every neuron: optic, central, sensory, visual_projection, descending..."""
    a = (pd.read_csv(ANN, sep='	', usecols=['root_id', 'super_class'], dtype={'root_id': 'int64'})
         .drop_duplicates('root_id').set_index('root_id').reindex(ids))
    return a.super_class.fillna('other').to_numpy()


def positions3d(ids):
    """True 3D position of every neuron, centred, longest axis scaled to -1..1 (z voxels are 10x x/y)."""
    a = (pd.read_csv(ANN, sep='	', usecols=['root_id', 'pos_x', 'pos_y', 'pos_z'], dtype={'root_id': 'int64'})
         .drop_duplicates('root_id').set_index('root_id').reindex(ids))
    p = np.stack([a.pos_x.fillna(a.pos_x.median()), a.pos_y.fillna(a.pos_y.median()),
                  a.pos_z.fillna(a.pos_z.median()) * 10], 1).astype(float)
    p -= (p.max(0) + p.min(0)) / 2
    return p / np.abs(p).max()


class Brain(Atlas):
    """The simulated brain: 138,639 neurons and 15 million synapses (about 2.5 GB)."""

    def __init__(self):
        super().__init__()
        self.neu, self.syn, self.mon = create_model(COMP, CON, P)
        self.pre = np.array(self.syn.i[:])                       # copies: brian returns live views
        self.w0 = np.array(self.syn.w[:])                        # volts, sign = excitatory/inhibitory
        self.net = Network(self.neu, self.syn, self.mon)

    def probe(self, wake=(), bind=(), will=(), ms_run=300, rate=150):
        """wake/bind/will: lists of type names. 'will' is the fly's own senses (also driven)."""
        idx = lambda names: np.unique(np.concatenate([self.groups[t] for t in names])) if names else np.array([], int)
        drive, cut = idx(list(wake) + list(will)), idx(bind)

        self._rest()
        if len(cut):
            wts = self.w0.copy()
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
