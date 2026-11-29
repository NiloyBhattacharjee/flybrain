"""POSSESSION

A puzzle game played on the real fruit fly brain (FlyWire v783, 138,639 neurons).
You are the thing in the dark. Each whisper runs the whole brain for 300 ms.
Nothing is scripted: every result comes from the wiring.

usage:  python possession.py [level]     play in the full-screen terminal app (tui.py)
        python possession.py --check     verify every level is solvable and not solved by doing nothing
"""
import sys

SUGAR, BITTER = ['LB3c', 'LB3b'], ['LB1a', 'LB1b', 'LB1c', 'LB1d']
SEIZURE = 5000
TRIALS = 1                     # one 300 ms run per whisper; every level clears its goal by a wide margin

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


def main():
    if '--check' in sys.argv:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        from brain import Brain
        return check(Brain())
    from tui import PossessionApp
    start = int(sys.argv[1]) - 1 if len(sys.argv) > 1 and sys.argv[1].isdigit() else None
    PossessionApp(start).run()


if __name__ == '__main__':
    main()
