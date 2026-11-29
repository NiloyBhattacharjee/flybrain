"""Live terminal monitor for the whole fly brain (127,400 neurons, FlyWire v630).

The brain runs in 20 ms chunks. After each chunk the screen shows which neurons
are firing, the whole-brain spike rate, and MN9, the motor neuron that drives feeding.

usage:  python monitor.py           live monitor   keys: [s] sugar on/off  [+/-] sugar rate  [q] quit
        python monitor.py --check   headless: 500 ms of sugar, fails unless MN9 fires
"""
import sys
import time
from collections import deque

import numpy as np
import pandas as pd
from brian2 import PoissonGroup, Synapses, Network, ms, Hz
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from model import create_model, default_params as P
from run_sugar import SUGAR, MN9, COMP, CON

CHUNK = 20 * ms
WINDOW = 10                    # chunks in the rate window (200 ms)
HIST = 60                      # chunks of history in sparklines
BARS = "▁▂▃▄▅▆▇█"


def build():
    ids = pd.read_csv(COMP, index_col=0).index
    flyid2i = {f: i for i, f in enumerate(ids)}
    neu, syn, mon = create_model(COMP, CON, P)
    targets = np.array([flyid2i[f] for f in SUGAR])
    # sugar stimulus as a PoissonGroup so its rate can change while running (model.py's PoissonInput can't)
    stim = PoissonGroup(len(targets), rates=P['r_poi'])
    link = Synapses(stim, neu, on_pre='v += w_stim', namespace={'w_stim': P['w_syn'] * P['f_poi']})
    link.connect(i=np.arange(len(targets)), j=targets)
    neu.rfc[targets] = 0 * ms
    net = Network(neu, syn, mon, stim, link)
    names = {flyid2i[f]: f'sugar_{k + 1}' for k, f in enumerate(SUGAR)} | {flyid2i[MN9]: 'MN9 feeding motor'}
    return net, mon, stim, np.asarray(ids), names, flyid2i[MN9]


def spark(values, top):
    top = max(top, 1e-9)
    return ''.join(BARS[min(len(BARS) - 1, int(v / top * (len(BARS) - 1)))] for v in values)


def check(net, mon, mn9):
    net.run(500 * ms)
    hits = int((np.asarray(mon.i[:]) == mn9).sum())
    print(f'{mon.num_spikes} spikes in 500 ms, MN9 fired {hits} times')
    assert hits > 0, 'MN9 silent: sugar did not reach the feeding motor neuron'
    print('OK')


def keys():
    try:
        import msvcrt
    except ImportError:        # ponytail: keys are Windows-only; add termios/select for mac/linux
        return []
    out = []
    while msvcrt.kbhit():
        out.append(msvcrt.getwch())
    return out


def render(st):
    head = Table.grid(expand=True)
    for _ in range(4):
        head.add_column()
    sugar = Text(f"SUGAR ON {st['rate']:.0f} Hz", style='bold black on yellow') if st['rate'] else Text('SUGAR OFF', style='bold white on grey23')
    head.add_row(
        Text(f"sim {st['t']:7.2f} s", style='bold'),
        Text(f"speed {st['speed']:.2f}× real time"),
        Text(f"{st['active']:,} / 127,400 neurons firing"),
        sugar,
    )

    pop = Text.assemble(('whole-brain spikes / 20 ms  ', 'grey62'), (spark(st['pop'], max(st['pop'], default=1)), 'cyan'),
                        (f"  {st['pop'][-1] if st['pop'] else 0:,}", 'bold cyan'))

    mn9_rate = st['mn9'][-1] if st['mn9'] else 0
    feeding = mn9_rate > 5
    mn9 = Text.assemble(
        ('MN9 feeding motor neuron  ', 'grey62'),
        (spark(st['mn9'], max(max(st['mn9'], default=0), 50)), 'magenta'),
        (f'  {mn9_rate:5.1f} Hz  ', 'bold magenta'),
        ('PROBOSCIS EXTENSION · the fly is trying to eat' if feeding else 'quiet', 'bold black on magenta' if feeding else 'grey50'),
    )

    top = Table(expand=True, box=None, header_style='grey62', pad_edge=False)
    top.add_column('#', width=3, justify='right')
    top.add_column('FlyWire ID', width=20)
    top.add_column('name', width=20)
    top.add_column('Hz', width=6, justify='right')
    top.add_column('')
    peak = st['top'][0][2] if st['top'] else 1
    for k, (fid, name, r) in enumerate(st['top'], 1):
        style = 'magenta' if name.startswith('MN9') else 'yellow' if name else 'white'
        top.add_row(str(k), str(fid), Text(name, style=style), f'{r:.0f}', Text('█' * int(r / max(peak, 1e-9) * 30), style=style))

    foot = Text('[s] sugar on/off   [+/-] sugar rate   [q] quit      rates over the last 200 ms of simulated time', style='grey50')
    return Panel(Group(head, Text(''), pop, mn9, Text(''), top, Text(''), foot),
                 title='[bold]Drosophila whole-brain model[/] · FlyWire v630 · 127,400 neurons · 14.7M connections',
                 border_style='grey37')


def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')   # old Windows consoles default to cp1252 and crash on bar glyphs
    console = Console()
    with console.status('Loading the connectome and building 14.7M synapses (takes a minute or two)...'):
        net, mon, stim, ids, names, mn9 = build()
    if '--check' in sys.argv:
        return check(net, mon, mn9)

    rate = float(P['r_poi'] / Hz)
    win, pop, mn9_hist = deque(maxlen=WINDOW), deque(maxlen=HIST), deque(maxlen=HIST)
    last, t0, sim0 = 0, time.time(), 0.0
    st = dict(t=0.0, speed=0.0, active=0, rate=rate, pop=pop, mn9=mn9_hist, top=[])
    # ponytail: SpikeMonitor keeps every spike (~1 GB/hour at full sugar); restart, or swap to a ring buffer for overnight runs
    with Live(render(st), console=console, screen=True, auto_refresh=False) as live:
        while True:
            for k in keys():
                if k == 'q':
                    return
                if k == 's':
                    rate = 0.0 if rate else float(P['r_poi'] / Hz)
                if k in '+=':
                    rate = min(400.0, (rate or 0) + 25)
                if k in '-_':
                    rate = max(0.0, rate - 25)
                stim.rates = rate * Hz
            net.run(CHUNK)
            n = mon.num_spikes
            new = np.asarray(mon.i[last:n])
            last = n
            win.append(new)
            counts = np.bincount(np.concatenate(list(win)), minlength=len(ids))
            secs = len(win) * float(CHUNK)
            order = np.argsort(counts)[::-1][:15]
            st.update(
                t=float(net.t), rate=rate, active=int((counts > 0).sum()),
                speed=(float(net.t) - sim0) / max(time.time() - t0, 1e-9),
                top=[(ids[i], names.get(i, ''), counts[i] / secs) for i in order if counts[i]],
            )
            pop.append(len(new))
            mn9_hist.append(counts[mn9] / secs)
            live.update(render(st), refresh=True)


if __name__ == '__main__':
    main()
