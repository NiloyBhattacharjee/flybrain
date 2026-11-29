"""Taste sugar with the whole fly brain (127,400 neurons, 14.7M connections, FlyWire v630).

Stimulates the right-side sugar-taste neurons (Shiu et al. 2024) and reports which
neurons respond, including MN9, the motor neuron that drives the proboscis to feed.

usage: python run_sugar.py [n_trials] [n_cores]
"""
import sys
from pathlib import Path
from model import run_exp, default_params as params
import utils as utl

COMP = './2023_03_23_completeness_630_final.csv'
CON = './2023_03_23_connectivity_630_final.parquet'
MN9 = 720575940660219265

SUGAR = [
    720575940624963786, 720575940630233916, 720575940637568838, 720575940638202345,
    720575940617000768, 720575940630797113, 720575940632889389, 720575940621754367,
    720575940621502051, 720575940640649691, 720575940639332736, 720575940616885538,
    720575940639198653, 720575940620900446, 720575940617937543, 720575940632425919,
    720575940633143833, 720575940612670570, 720575940628853239, 720575940629176663,
    720575940611875570,
]

if __name__ == '__main__':
    N_RUN = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    N_PROC = int(sys.argv[2]) if len(sys.argv) > 2 else 3   # ponytail: ~1.5 GB RAM per core; raise on a bigger machine
    Path('./results/local').mkdir(parents=True, exist_ok=True)
    params['n_run'] = N_RUN
    run_exp('sugarR', SUGAR, './results/local', COMP, CON, params=params, n_proc=N_PROC, force_overwrite=True)

    df = utl.load_exps(['./results/local/sugarR.parquet'])
    names = {f: f'sugar_{i + 1}' for i, f in enumerate(SUGAR)} | {MN9: 'MN9 (feeding motor neuron)'}
    rate, _ = utl.get_rate(df, t_run=float(params['t_run']), n_run=N_RUN, flyid2name=names)
    rate = rate.sort_values('sugarR', ascending=False)

    print(f'\n{len(rate)} of 127,400 neurons fired. Top 20 (Hz):')
    print(rate.head(20).to_string())
    mn9 = rate['sugarR'].get(MN9, 0.0)
    print(f'\nMN9 rank {list(rate.index).index(MN9) + 1 if MN9 in rate.index else "-"}, rate {mn9:.1f} Hz')
    assert mn9 > 0, 'MN9 silent: sugar did not reach the feeding motor neuron'
    print('Sugar in, feeding motor neuron out: the connectome alone produced the feeding command.')
