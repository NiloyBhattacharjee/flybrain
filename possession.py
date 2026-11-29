"""POSSESSION

A puzzle game played on the real fruit fly brain (FlyWire v783, 138,639 neurons).
You are the thing in the dark. Each whisper runs the whole brain for 300 ms, twice.
Nothing is scripted: every result comes from the wiring.

usage:  python possession.py [level]     play (optionally start at a level number)
        python possession.py --check     verify every level is solvable and not solved by doing nothing
"""
import sys

from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

VOID, BONE, DIM, AMBER, RED = 'medium_purple1', 'wheat1', 'grey50', 'orange1', 'indian_red'
SUGAR, BITTER = ['LB3c', 'LB3b'], ['LB1a', 'LB1b', 'LB1c', 'LB1d']
SEIZURE = 5000
TRIALS = 2

LEVELS = [
    dict(name='First Whisper',
         story='It has wandered close. A fly, on the rim of something sweet it has not noticed yet. '
               'Its tongue is lined with sugar neurons, LB3c. Wake them and it will want to eat.',
         goal=('MN9', '>=', 20), will=[], max_wake=1, max_bind=0, whispers=3, par=1,
         hints=['Type: wake LB3c   then: whisper'],
         solution=dict(wake=['LB3c'])),
    dict(name='A Different Hunger',
         story='The sugar neurons have gone numb to you. Find another taste that still opens its mouth.',
         goal=('MN9', '>=', 20), will=[], max_wake=1, max_bind=0, whispers=4, par=2, ban_wake=SUGAR,
         hints=['List its tastes:  senses gustatory', 'Not all hunger is sweet. Salt can be wanted too.'],
         solution=dict(wake=['LB3d'])),
    dict(name='The Bitter Lesson',
         story='Now it tastes sugar on its own and it is eating. You want it to stop. '
               'You may only wake. You may not bind.',
         goal=('MN9', '<=', 10), will=['LB3c'], max_wake=4, max_bind=0, whispers=4, par=2,
         hints=['What does a fly spit out?', 'senses bitter. One bitter sense is not enough to overrule sugar.'],
         solution=dict(wake=BITTER)),
    dict(name='Severance',
         story='It eats again. This time cut a single thread between its tongue and its mouth. '
               'You may bind one kind of neuron, but not the taste neurons themselves.',
         goal=('MN9', '<=', 10), will=['LB3c'], max_wake=0, max_bind=1, whispers=6, par=3, bind_taste=False,
         hints=['trace MN9  shows who talks to the feeding motor neuron. + excites it, − silences it.',
                'Of everything that excites MN9, only one thread carries the sugar signal.'],
         solution=dict(bind=['CB0553'])),
    dict(name='Strings',
         story='No tastes at all now, and the thread you cut is burned. '
               'Reach past its senses and pull another string that opens its mouth.',
         goal=('MN9', '>=', 20), will=[], max_wake=1, max_bind=0, whispers=6, par=3, ban_wake_taste=True,
         ban_wake=['CB0553'],
         hints=['trace MN9', 'Descending neurons (DN...) carry commands down to the mouth. Try the ones with +.'],
         solution=dict(wake=['DNge059'])),
    dict(name='Convulsion',
         story='Enough subtlety. Drown it. Make more than 5,000 of its neurons fire at once with a single whisper.',
         goal=('firing', '>=', SEIZURE), will=[], max_wake=1, max_bind=0, whispers=5, par=3,
         hints=['One of the sweet senses is wired into something that cannot stop.',
                'senses sugar'],
         solution=dict(wake=['LB3b'])),
    dict(name='Possession',
         story='It has learned. It tastes sugar and poison together and refuses to eat. '
               'Make it eat anyway. Bind one kind of neuron. Not its senses.',
         goal=('MN9', '>=', 20), will=['LB3c'] + BITTER, max_wake=0, max_bind=1, whispers=7, par=4, bind_taste=False,
         hints=['Whisper with nothing queued, then compare with what sugar alone wakes.',
                'Somewhere between bitter and MN9 is a neuron that says no. It fires only when it tastes bitter.'],
         solution=dict(bind=['CB0219'])),
]

HELP = """[b]COMMANDS[/]
  [b]wake[/] [i]TYPE[/]       turn a neuron type ON for the next whisper      e.g.  wake LB3c
  [b]bind[/] [i]TYPE[/]       turn a neuron type OFF for the next whisper     e.g.  bind CB0553
  [b]whisper[/]         run the brain and see what happens (uses 1 whisper)
  [b]senses[/] [i]WORD[/]     search neuron types by name or job               e.g.  senses bitter
  [b]trace[/] [i]TYPE[/]      show what a type connects to (free)              e.g.  trace MN9
  [b]drop[/] [i]TYPE[/] · [b]clear[/] · [b]hint[/] · [b]look[/] · [b]help[/] · [b]skip[/] · [b]quit[/]"""

HOW = """[b]HOW IT WORKS[/]
  • The brain is made of named [b]neuron types[/]. Two matter most:
      [b]LB3c[/]  sugar-tasting neurons on its tongue
      [b]MN9[/]   the motor neuron that opens its mouth to eat. MN9 firing = the fly eating.
  • [b]wake[/] turns a type ON, [b]bind[/] turns a type OFF. Then [b]whisper[/] runs the brain for 300 ms.
  • You'll see how fast MN9 fired (times per second, Hz) and which other neurons lit up.
  • Each level has one goal and a few whispers. Use [b]trace[/] and [b]senses[/] to investigate for free."""


def metric(brain, level, rates):
    kind = level['goal'][0]
    return int((rates > 0).sum()) if kind == 'firing' else brain.type_rate(rates, kind)


def legal(brain, level, wake, bind):
    taste = lambda t: brain.klass.get(t) == 'gustatory'
    if len(wake) > level['max_wake']:
        return f"You can wake at most {level['max_wake']} kind(s) of neuron here."
    if len(bind) > level['max_bind']:
        return f"You can bind at most {level['max_bind']} kind(s) of neuron here."
    if any(t in level.get('ban_wake', []) for t in wake):
        return 'Those neurons no longer answer you.'
    if level.get('ban_wake_taste') and any(taste(t) for t in wake):
        return 'Its senses are closed to you. Reach deeper.'
    if level.get('bind_taste') is False and any(taste(t) for t in bind):
        return 'You cannot bind its senses. Bind something inside.'
    return None


def whisper(brain, level, wake, bind):
    """Average the goal metric over TRIALS runs; return (value, last rates)."""
    vals = []
    for _ in range(TRIALS):
        rates = brain.probe(wake=wake, bind=bind, will=level['will'])
        vals.append(metric(brain, level, rates))
    return sum(vals) / len(vals), rates


def met(level, v):
    _, op, x = level['goal']
    return v >= x if op == '>=' else v <= x


def goal_text(level):
    kind, op, x = level['goal']
    what = 'neurons firing' if kind == 'firing' else f'{kind} Hz'
    return f"{what} {'≥' if op == '>=' else '≤'} {x:,}"


def goal_plain(level):
    kind, op, x = level['goal']
    if kind == 'firing':
        return f'Make at least {x:,} neurons fire at once.'
    if op == '>=':
        return f'Make it EAT: {kind} must fire at least {x} times per second.'
    return f'Make it STOP eating: {kind} must fire at most {x} times per second.'


def check(brain):
    ok = True
    for n, lv in enumerate(LEVELS, 1):
        base, _ = whisper(brain, lv, [], [])
        sol = lv['solution'] or {}
        v, _ = whisper(brain, lv, sol.get('wake', []), sol.get('bind', []))
        err = legal(brain, lv, sol.get('wake', []), sol.get('bind', []))
        good = lv['solution'] is not None and not err and met(lv, v) and not met(lv, base)
        ok &= good
        print(f"{'OK ' if good else 'BAD'} {n}. {lv['name']:20s} nothing: {base:8.1f}   solution {sol}: {v:8.1f}   {err or ''}")
    assert ok, 'some level is unsolvable or solved by doing nothing'
    print('all levels OK')


def play(brain, console, start):
    console.print(Panel(Text.assemble(
        ('You are the thing in the dark.\n\n', f'bold {VOID}'),
        ('Something small has wandered close enough to touch. ', BONE),
        (f'{brain.n:,} neurons, every one of them wired exactly as in a real fruit fly. ', BONE),
        ('You can whisper to any of them.\n\n', BONE),
        ('Nothing that happens is scripted. Every result comes from the real wiring.', DIM)),
        title='[b]POSSESSION · a real fly brain[/]', border_style=VOID, padding=(1, 2)))
    console.print(HOW)
    console.print()
    console.print(HELP)
    stars = {}
    n = start
    while n < len(LEVELS):
        lv = LEVELS[n]
        result = level_loop(brain, console, n, lv)
        if result == 'quit':
            break
        if result is not None:
            stars[n] = result
        n += 1
    if len(stars) == len(LEVELS):
        console.print(Panel(Text.assemble(
            ('It no longer knows which wants are its own.\n\n', f'bold {VOID}'),
            (f"{sum(stars.values())} of {3 * len(LEVELS)} stars.", BONE)), border_style=VOID, padding=(1, 2)))


def brief(console, n, lv):
    rules = [f"[bold {VOID}]GOAL[/]  {goal_plain(lv)}",
             f"[b]YOU MAY[/]  wake up to {lv['max_wake']} type(s) · bind up to {lv['max_bind']} type(s) · {lv['whispers']} whispers"]
    if lv['will']:
        rules.append(f"[{AMBER}]ALREADY ON[/]  it is tasting {', '.join(lv['will'])} by itself, every whisper")
    if n == 0:
        rules.append(f"[{DIM}]Try:  wake LB3c   then   whisper[/]")
    console.print(Panel('\n'.join([f'[{BONE}]{lv["story"]}[/]', ''] + rules),
                        title=f"[b]{n + 1}/{len(LEVELS)} · {lv['name']}[/]", border_style=VOID, padding=(1, 2)))


def level_loop(brain, console, n, lv):
    brief(console, n, lv)
    wake, bind, left, hint_i = [], [], lv['whispers'], 0
    while True:
        queue = ' '.join([f'[{AMBER}]wake {t}[/]' for t in wake] + [f'[{VOID}]bind {t}[/]' for t in bind]) or f'[{DIM}]queue empty[/]'
        try:
            raw = console.input(f'[{DIM}]{left} whispers · [/]{queue} [{VOID}]›[/] ').strip()
        except (EOFError, KeyboardInterrupt):
            return 'quit'
        cmd, _, arg = raw.partition(' ')
        cmd = cmd.lower()
        if cmd in ('quit', 'exit', 'q'):
            return 'quit'
        if cmd == 'help':
            console.print(HELP)
        elif cmd == 'look':
            brief(console, n, lv)
        elif cmd == 'skip':
            return None
        elif cmd == 'hint':
            console.print(f'[{VOID}]{lv["hints"][min(hint_i, len(lv["hints"]) - 1)]}[/]')
            hint_i += 1
        elif cmd == 'clear':
            wake, bind = [], []
        elif cmd in ('senses', 'types'):
            rows = brain.catalog(arg)
            t = Table(box=None, header_style=DIM)
            for c in ('type', 'role', 'neurons'):
                t.add_column(c)
            for name, role, k in rows[:40]:
                t.add_row(name, role, str(k))
            console.print(t if rows else f'[{DIM}]nothing matches "{arg}"[/]')
            if len(rows) > 40:
                console.print(f'[{DIM}]{len(rows) - 40} more. Narrow the word.[/]')
        elif cmd in ('trace', 'wake', 'bind', 'drop'):
            t = brain.find(arg)
            if not t:
                console.print(f'[{RED}]No neuron type called "{arg}". Try: senses {arg}[/]')
            elif cmd == 'trace':
                show_trace(console, brain, t)
            elif cmd == 'drop':
                wake, bind = [x for x in wake if x != t], [x for x in bind if x != t]
            else:
                nw, nb = (wake + [t], bind) if cmd == 'wake' else (wake, bind + [t])
                err = legal(brain, lv, nw, nb)
                if err:
                    console.print(f'[{RED}]{err}[/]')
                elif t not in wake + bind:
                    wake, bind = nw, nb
        elif cmd in ('whisper', 'run', 'w'):
            left -= 1
            with console.status(f'[{VOID}]whispering into {brain.n:,} neurons...[/]'):
                v, rates = whisper(brain, lv, wake, bind)
            show_result(console, brain, lv, v, rates)
            if met(lv, v):
                used = lv['whispers'] - left
                s = 3 if used <= lv['par'] else 2 if used <= lv['par'] + 2 else 1
                console.print(Panel(f"[bold {VOID}]It obeys.[/]  [{AMBER}]{'★' * s}{'☆' * (3 - s)}[/]  [{DIM}]{used} whisper(s), par {lv['par']}[/]",
                                    border_style=VOID))
                return s
            if left == 0:
                console.print(f'[{RED}]It slips away from you. The level starts again.[/]')
                return level_loop(brain, console, n, lv)
        elif raw:
            console.print(f'[{DIM}]Unknown command. Type help.[/]')


def show_trace(console, brain, t):
    down, up = brain.trace(t, 8)
    console.print(f'[b]{t}[/]  [{DIM}]{brain.role.get(t, "")} · {len(brain.groups[t])} neuron(s)[/]')
    tab = Table(box=None, header_style=DIM)
    for c in ('talks to', 'syn', '', '', 'hears from', 'syn', ''):
        tab.add_column(c)
    for i in range(max(len(down), len(up))):
        d = down[i] if i < len(down) else ('', '', '', '')
        u = up[i] if i < len(up) else ('', '', '', '')
        tab.add_row(d[0], str(d[2]), d[3], '   ', u[0], str(u[2]), u[3])
    console.print(tab)
    console.print(f'[{DIM}]+ excites, − silences. syn = synapse count.[/]')


def show_result(console, brain, lv, v, rates):
    firing = int((rates > 0).sum())
    kind, op, x = lv['goal']
    got = f'{v:,.0f} neurons fired' if kind == 'firing' else f'{kind} fired {v:.0f} times per second'
    need = f"needed {'at least' if op == '>=' else 'at most'} {x:,}"
    verdict = f'[bold {VOID}]✓ goal reached[/]' if met(lv, v) else f'[bold {AMBER}]✗ not yet[/]'
    line = f'[b]{got}[/]  ({need})   {verdict}'
    tab = Table(box=None, header_style=DIM)
    for c in ('responding type', 'role', 'Hz', 'firing'):
        tab.add_column(c)
    for t, role, hz, frac in brain.responders(rates, 10):
        style = f'bold {VOID}' if t == kind else ''
        tab.add_row(Text(t, style=style), role, f'{hz:.0f}', frac)
    seizure = f'\n[bold {RED}]It convulses. {firing:,} neurons fire at once.[/]' if firing >= SEIZURE else ''
    console.print(Panel(Group(Text.from_markup(line + seizure), tab), border_style='grey37',
                        subtitle=f'[{DIM}]{firing:,} of {brain.n:,} neurons fired · last of {TRIALS} trials[/]'))


def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    console = Console()
    with console.status('Something stirs. Loading 138,639 neurons and 15 million synapses...'):
        from brain import Brain
        brain = Brain()
    if '--check' in sys.argv:
        return check(brain)
    start = int(sys.argv[1]) - 1 if len(sys.argv) > 1 and sys.argv[1].isdigit() else 0
    play(brain, console, max(0, min(start, len(LEVELS) - 1)))


if __name__ == '__main__':
    main()
