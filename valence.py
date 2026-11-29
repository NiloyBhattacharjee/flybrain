"""Which neurons respond only to good things, and which only to bad things.  python valence.py

We can't ask a fly what it feels. This finds, in the real wiring, the neurons that fire for
attractive tastes (sugar, salt) but never for bitter or a looming threat ("pleasure circuits"),
and the ones that fire for bitter or a threat but never for sugar or salt ("pain circuits").
The fly's dopamine reward/punishment cells (PAM, PPL1) would be the textbook choice, but in this
model taste never reaches them unless the whole brain floods, so they can't be used honestly.

Saves data/valence.npz: index arrays and each group's reference rate (its rate under its own stimulus).
"""
import numpy as np

BITTER = ['LB1a', 'LB1b', 'LB1c', 'LB1d']
SENSORY = ['LB3c', 'LB3d', 'LB3a', 'LPLC2', 'BM_Ant', 'BM_Fr', 'BM_FrOr', 'BM_Hau'] + BITTER
OUT = 'data/valence.npz'
RUNS = 3


def build(b):
    sens = set(np.concatenate([b.groups[t] for t in SENSORY]).tolist())

    def fired(wake):
        s = set()
        for _ in range(RUNS):
            s |= set(np.flatnonzero(b.probe(wake=wake) > 0).tolist())
        return s

    sugar, salt, bitter, threat = fired(['LB3c']), fired(['LB3d']), fired(BITTER), fired(['LPLC2'])
    good = (sugar | salt) - (bitter | threat) - sens
    pain_bitter = bitter - (sugar | salt) - sens
    pain_threat = threat - (sugar | salt) - sens
    sets = {k: np.array(sorted(v)) for k, v in
            dict(pleasure=good, pain_bitter=pain_bitter, pain_threat=pain_threat).items()}
    refs = {'pleasure': ['LB3c'], 'pain_bitter': BITTER, 'pain_threat': ['LPLC2']}
    out = dict(sets)
    for k, wake in refs.items():
        out[k + '_ref'] = np.mean([b.probe(wake=wake)[sets[k]].mean() for _ in range(RUNS)])
    return out


def load():
    d = np.load(OUT)
    return {k: d[k] for k in d.files}


if __name__ == '__main__':
    from brian2.utils.logger import BrianLogger
    BrianLogger.log_level_error()
    from brain import Brain
    b = Brain()
    v = build(b)
    np.savez(OUT, **v)
    for k in ('pleasure', 'pain_bitter', 'pain_threat'):
        print(f'{k:12s} {len(v[k]):4d} neurons   reference rate {float(v[k + "_ref"]):5.1f} Hz')
    assert len(v['pleasure']) and len(v['pain_bitter']) and len(v['pain_threat'])
    print('saved', OUT)
