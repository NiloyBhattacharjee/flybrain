"""Headless Fly Lab for the Godot game: world + live brain + feelings + learning + missions.

One call to step() = 50 ms of brain time: the fly senses its world, the brain runs, the fly reacts and
walks. Uses the same world rules as the terminal Lab (lab.World) and the same brain (fastbrain).
"""
import time
from collections import deque

import numpy as np

import valence
from brain import super_classes
from lab import (World, SENSOR_TYPES, BITTER, TOUCH, FRUITY, MUSTY, ODOR_ORNS, CHUNK_MS, FEED_HZ, ESCAPE_HZ,
                 SPEEDS, LEARNED_TURN, SCENE_NOTE)

SENSES = {'sugar': ['LB3c'], 'bitter': BITTER, 'salt': ['LB3d'], 'water': ['LB3a'], 'touch': TOUCH,
          'shadow': ['LPLC2'], 'fruity': FRUITY, 'musty': MUSTY}
MISSIONS = [  # id, title, how, points
    ('feed', 'Feed the fly', 'Give it sugar and let it eat 10 bites.', 100),
    ('scare', 'Make it run', 'Scare it with a shadow until it jumps away.', 100),
    ('bliss', 'Pure pleasure', 'Get its pleasure circuits to 90%.', 150),
    ('veto', 'Bitter wins', 'Give it sugar and poison together: bitter cancels the urge to eat.', 150),
    ('give_up', 'Too frustrated', 'Cover its mouth next to sugar until it gives up.', 200),
    ('learn_bad', 'Teach it fear', 'Teach it that the musty smell means pain.', 200),
    ('avoid', 'It remembers', 'Watch it turn away from a smell it learned is bad.', 250),
    ('learn_good', 'Sweet memory', 'Teach it that the fruity smell means food.', 200),
    ('opto_jump', 'Remote control', 'In Brain mode, activate its escape neuron and make it jump with no threat.', 150),
    ('opto_mouth', 'Phantom taste', 'Activate its sugar neurons with no sugar: it reaches out to eat thin air.', 150),
    ('false_memory', 'Implant a memory', 'Pair the musty smell with reward dopamine until it likes poison\'s smell.', 300),
]
# optogenetics: real neuron groups the player can switch on or silence (Brain mode)
STIM = [  # key, label, neuron types (or prefix*), what it is
    ('sugar_n', 'Sugar taste neurons', ['LB3c'], 'senses'),
    ('bitter_n', 'Bitter taste neurons', BITTER, 'senses'),
    ('loom_n', 'Looming detectors (LPLC2)', ['LPLC2'], 'senses'),
    ('fruity_n', 'Fruity smell receptors', FRUITY, 'senses'),
    ('musty_n', 'Musty smell receptors', MUSTY, 'senses'),
    ('touch_n', 'Head touch bristles', TOUCH, 'senses'),
    ('reward', 'Reward dopamine (PAM)', ['PAM*'], 'teaching'),
    ('punish', 'Punishment dopamine (PPL1)', ['PPL1*'], 'teaching'),
    ('mn9', 'Feeding motor neuron (MN9)', ['MN9'], 'decisions'),
    ('gf', 'Escape neuron (giant fiber)', ['DNp01'], 'decisions'),
]
REGIONS = ['optic', 'central', 'sensory', 'visual_projection', 'ascending', 'descending', 'sensory_ascending',
           'visual_centrifugal', 'motor', 'endocrine', 'other']


class Sim:
    def __init__(self, brain):
        self.b, self.world = brain, World()
        v = valence.load()
        self.val = v
        n = brain.n
        self.cat = np.zeros(n, np.int8)                        # colour category per neuron (for the 3D brain)
        self.cat[v['pleasure']] = 10
        self.cat[np.concatenate([v['pain_bitter'], v['pain_threat']])] = 11
        self.cat[np.concatenate([ix for t, ix in brain.groups.items() if t.startswith(('KC', 'MBON'))])] = 13
        self.cat[np.concatenate([brain.groups[t] for t in SENSOR_TYPES])] = 6
        self.cat[np.concatenate([brain.groups['MN9'], brain.groups['DNp01']])] = 12
        self.joy = self.hurt = 0.0
        self.values, self.teach = {}, (0.0, 0.0)
        self.t, self.slow, self.speed, self.budget = 0.0, 1.0, 1, 0.0
        self.paused = False
        self.done, self.score, self.veto_run = set(), 0, 0
        self.note = SCENE_NOTE['roam']
        expand = lambda ts: [t for p in ts for t in ([g for g in brain.groups if g.startswith(p[:-1])] if p.endswith('*') else [p])]
        self.stim_types = {k: expand(ts) for k, _, ts, _ in STIM}
        self.stim_idx = {k: np.concatenate([brain.groups[t] for t in ts]) for k, ts in self.stim_types.items()}
        self.stim = {k: 'off' for k, *_ in STIM}               # off | on | silenced
        self.log = deque(maxlen=7)
        self.was = {'eating': False, 'teach': (0.0, 0.0)}
        regions = super_classes(brain.ids)
        self.region = np.array([REGIONS.index(r) if r in REGIONS else len(REGIONS) - 1 for r in regions], np.int8)
        drive = [t for k in ('sugar_n', 'bitter_n', 'loom_n', 'fruity_n', 'musty_n', 'touch_n', 'mn9', 'gf')
                 for t in self.stim_types[k]]
        brain.live_start(list(dict.fromkeys(SENSOR_TYPES + drive)))

    # ---- player commands from the game
    def command(self, c):
        w, name = self.world, c.get('name', '')
        cmd = c.get('cmd')
        if cmd == 'action':
            if name in ('sugar', 'salt', 'water', 'bitter'):
                w.give(name)
            elif name == 'scare':
                w.scare()
            elif name == 'keep':
                w.keep_scaring = not w.keep_scaring
                w.next_scare = 0
            elif name == 'mouth':
                w.mouth_blocked = not w.mouth_blocked
            elif name == 'glass':
                w.glass_in_front()
            elif name == 'take':
                w.take_food()
            elif name == 'forget':
                self.b.forget()
            elif name == 'walk':
                w.walking = not w.walking
            elif name == 'speed':
                self.speed = (self.speed + 1) % len(SPEEDS)
            elif name == 'pause':
                self.paused = not self.paused
        elif cmd == 'scene' and name in SCENE_NOTE:
            w.scene(name)
            self.note = SCENE_NOTE[name]
        elif cmd == 'place':
            w.place(int(c['x']), int(c['y']), c.get('kind', 'rock'))
        elif cmd == 'move':
            w.move(int(c.get('dx', 0)), int(c.get('dy', 0)))
        elif cmd == 'stim' and name in self.stim:
            mode = c.get('mode', 'on')
            new = 'off' if self.stim[name] == mode else mode           # pressing the same mode again turns it off
            if hasattr(self.b, 'silence') and name not in ('reward', 'punish'):
                self.b.silence(self.stim_types[name], new == 'silenced')
            self.stim[name] = new
            label = next(l for k, l, *_ in STIM if k == name)
            self.note_event({'on': f'you switched on: {label}', 'silenced': f'you silenced: {label}',
                             'off': f'back to normal: {label}'}[new])

    # ---- one 50 ms step of brain time
    def step(self):
        b, w = self.b, self.world
        t0 = time.perf_counter()
        teach = w.teaching()
        if self.stim['reward'] == 'on':
            teach = (1.0, teach[1])
        if self.stim['punish'] == 'on':
            teach = (teach[0], 1.0)
        if self.stim['reward'] == 'silenced':
            teach = (0.0, teach[1])
        if self.stim['punish'] == 'silenced':
            teach = (teach[0], 0.0)
        senses = w.senses()
        for k, mode in self.stim.items():
            if k in ('reward', 'punish'):
                continue
            for t in self.stim_types[k]:
                if mode == 'on':
                    senses[t] = 150.0
                elif mode == 'silenced':
                    senses.pop(t, None)
        rates = b.live_step(senses, CHUNK_MS, *teach)
        self.values, self.teach = b.odor_values() if hasattr(b, 'ls') else {}, teach
        spent = time.perf_counter() - t0
        self.t += CHUNK_MS / 1000
        self.slow += 0.2 * (max(1.0, spent / (CHUNK_MS / 1000)) - self.slow)
        sense = {k: max(b.type_rate(rates, t) for t in ts) for k, ts in SENSES.items()}
        eat, run = b.type_rate(rates, 'MN9'), b.type_rate(rates, 'DNp01')
        v = self.val
        level = lambda k: rates[v[k]].mean() / float(v[k + '_ref'])
        self.joy += 0.35 * (min(1.0, level('pleasure')) - self.joy)
        self.hurt += 0.35 * (min(1.0, max(level('pain_bitter'), level('pain_threat'))) - self.hurt)
        events = w.react(eat, run, sense['touch'], self.hurt, self.values)
        self.budget += (CHUNK_MS / 1000) / SPEEDS[self.speed][1]   # walking steps between brain updates
        while self.budget >= 1:
            w.step()
            self.budget -= 1
        new = self.check_missions(events, eat)
        self.brain_events(events, eat, teach, new)
        lit = np.flatnonzero(rates > 0)
        lit = lit[np.argsort(-rates[lit])][:1500]
        for k in ('reward', 'punish'):                                   # dopamine stimulation shows on the brain
            if teach[0 if k == 'reward' else 1]:
                lit = np.concatenate([lit, self.stim_idx[k]])
        return {
            'type': 'state', 't': round(self.t, 2), 'slow': round(self.slow, 2), 'paused': self.paused,
            'fly': list(w.fly), 'heading': w.heading, 'doing': w.doing, 'eating': w.eating,
            'escaped': w.escaped, 'mouth': w.mouth_blocked, 'walking': w.walking, 'speed': SPEEDS[self.speed][0],
            'shadow': -1.0 if w.shadow is None else round(w.loom(), 2), 'keep': w.keep_scaring,
            'eat': round(eat), 'run': round(run), 'joy': round(self.joy, 3), 'hurt': round(self.hurt, 3),
            'frus': round(w.frustration, 3), 'gave_up': bool(w.gave_up),
            'values': {k: round(x, 3) for k, x in self.values.items()}, 'teach': list(teach),
            'senses': {k: round(x) for k, x in sense.items()}, 'firing': int(len(lit)),
            'items': [[x, y, k, a] for (x, y), (k, a) in w.items.items()],
            'glass': [list(p) for p in w.glass], 'rocks': [list(p) for p in w.rocks],
            'why': self.explain(eat, run), 'events': events, 'new_missions': new, 'score': self.score,
            'missions': [[m, title, how, pts, m in self.done] for m, title, how, pts in MISSIONS],
            'lit': lit.tolist(), 'probing': w.probing, 'stims': self.stim, 'log': list(self.log),
        }

    def check_missions(self, events, eat):
        w, got = self.world, []
        tastes = set(w.contact())
        self.veto_run = self.veto_run + 1 if {'sugar', 'bitter'} <= tastes and eat < FEED_HZ else 0
        hit = {
            'feed': w.eaten >= 10, 'scare': 'escape' in events, 'bliss': self.joy >= 0.9,
            'veto': self.veto_run >= 6, 'give_up': 'gave_up' in events,
            'learn_bad': self.values.get('musty', 0) <= -0.2, 'avoid': 'avoid_smell' in events,
            'learn_good': self.values.get('fruity', 0) >= 0.3,
            'opto_jump': 'escape' in events and self.stim['gf'] == 'on' and w.shadow is None,
            'opto_mouth': self.stim['sugar_n'] == 'on' and w.probing and not w.contact(),
            'false_memory': self.values.get('musty', 0) >= 0.2,
        }
        for m, title, _, pts in MISSIONS:
            if hit[m] and m not in self.done:
                self.done.add(m)
                self.score += pts
                got.append(title)
        return got

    def note_event(self, text):
        seen = self.__dict__.setdefault('seen', {})
        if self.t - seen.get(text, -99.0) < 3.0:
            return                                                     # the same event at most every 3 s
        seen[text] = self.t
        self.log.appendleft(f'{self.t:.1f}s   {text}')

    def brain_events(self, events, eat, teach, missions):
        w = self.world
        if 'escape' in events:
            self.note_event('giant fiber fired: it jumped away')
        if w.eating and not self.was['eating']:
            self.note_event('feeding command (MN9): it starts to eat')
        if 'gave_up' in events:
            self.note_event('frustration: it gave up on the food')
        if 'avoid_smell' in events and 'avoid_smell' not in self.was.get('events', []):
            self.note_event('memory steered it away from a bad smell')
        if 'seek_smell' in events and 'seek_smell' not in self.was.get('events', []):
            self.note_event('memory pulls it toward a good smell')
        smell = ', '.join(w.odor_levels()) or 'no smell'
        if teach[0] and not self.was['teach'][0]:
            self.note_event(f'reward dopamine: learning ({smell})')
        if teach[1] and not self.was['teach'][1]:
            self.note_event(f'punishment dopamine: learning ({smell})')
        for m in missions:
            self.note_event(f'mission complete: {m}')
        self.was = {'eating': w.eating, 'teach': teach, 'events': events}

    def explain(self, eat, run):
        w = self.world
        tastes = w.contact()
        out = [f'It is {w.doing}.']
        if w.shadow is not None:
            out.append('A shadow swoops in: its looming detectors drive the escape neuron.')
        if tastes:
            out.append(f'Its feet touch {" and ".join(tastes)}.')
        if eat >= FEED_HZ and w.mouth_blocked and not w.gave_up:
            out.append(f'Its brain says EAT ({eat:.0f} Hz) but its mouth is covered. Frustration {100 * w.frustration:.0f}%.')
        if {'sugar', 'bitter'} <= set(tastes) and eat < FEED_HZ:
            out.append('The bitter taste cancels the urge to eat.')
        if w.doing.startswith('avoiding the'):
            out.append('It remembers that smell means pain, so it turns away before touching anything.')
        elif w.doing.startswith('following the'):
            out.append('It remembers that smell means food, so it heads toward it.')
        if self.teach[1]:
            out.append('Punishment dopamine: it is learning the smell around it means pain.')
        elif self.teach[0] and w.odor_levels():
            out.append('Reward dopamine: it is learning the smell around it means food.')
        if tastes == ['water']:
            out.append('Water reaches its taste neurons but nothing answers: this model has no thirst.')
        if len(out) == 1:
            out.append(self.note)
        return ' '.join(out)


def self_check():
    """Run a few seconds of the real brain: sugar -> eat -> 'feed' mission."""
    from fastbrain import FastBrain
    b = FastBrain(seed=3, fix_smell=True)
    b.enable_learning(ODOR_ORNS, rate=0.15)
    s = Sim(b)
    s.command({'cmd': 'action', 'name': 'sugar'})
    for _ in range(60):
        st = s.step()
    assert st['eat'] >= 0 and 'feed' in s.done and st['joy'] > 0.3, (st['eat'], s.done, st['joy'])
    s.command({'cmd': 'scene', 'name': 'roam'})
    s.command({'cmd': 'action', 'name': 'scare'})
    for _ in range(30):
        st = s.step()
    assert 'scare' in s.done, s.done
    s.command({'cmd': 'scene', 'name': 'roam'})
    s.command({'cmd': 'stim', 'name': 'gf', 'mode': 'on'})            # escape neuron on: jumps, no threat
    for _ in range(20):
        st = s.step()
    assert 'opto_jump' in s.done, ('opto', s.done, st['run'])
    s.command({'cmd': 'stim', 'name': 'gf', 'mode': 'on'})            # off again
    s.command({'cmd': 'stim', 'name': 'mn9', 'mode': 'silenced'})     # silence the feeding neuron
    s.command({'cmd': 'action', 'name': 'sugar'})
    for _ in range(30):
        st = s.step()
    assert st['eat'] < 20 and not st['eating'], ('silenced MN9 still eats', st['eat'])
    print('log:', st['log'][:4])
    print('sim OK: missions', sorted(s.done), 'score', s.score, 'state keys', len(st))


if __name__ == '__main__':
    self_check()
