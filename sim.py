"""Headless Fly Lab for the Godot game: world + live brain + feelings + learning + missions.

One call to step() = 50 ms of brain time: the fly senses its world, the brain runs, the fly reacts and
walks. Uses the same world rules as the terminal Lab (lab.World) and the same brain (fastbrain).
"""
import csv
import os
import base64
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import room
import valence
from brain import super_classes, annotation
from lab import (World, SENSOR_TYPES, BITTER, TOUCH, FRUITY, MUSTY, VINEGAR, CVA, ODOR_ORNS, CHUNK_MS, FEED_HZ, ESCAPE_HZ,
                 SPEEDS, LEARNED_TURN, SCENE_NOTE, CMD_HZ, MALE_SMELLS, TEMP_TYPES)
import math
from fastbrain import W_SYN

SENSES = {'sugar': ['LB3c'], 'bitter': BITTER, 'salt': ['LB3d'], 'water': ['LB3a'], 'touch': TOUCH,
          'shadow': ['LPLC2'], 'fruity': FRUITY, 'musty': MUSTY, 'vinegar': VINEGAR, 'cva': CVA,
          'heat': TEMP_TYPES['heat'], 'cold': TEMP_TYPES['cold'],
          'sight': ['L1', 'L2', 'Mi1', 'Tm3', 'Tm1', 'Tm2', 'T4a', 'T4b', 'T4c', 'T4d', 'T5a', 'T5b', 'T5c', 'T5d']}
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
    ('moonwalk', 'Moonwalk', 'Activate its moonwalker neurons (MDN) and make it walk backward.', 150),
    ('circle', 'Puppet steering', 'Activate one DNa02 steering neuron until it turns a full circle.', 200),
    ('sleep', 'Lights out', 'Leave it alone: a calm fly falls asleep, sooner at night.', 100),
    ('deprive', 'Sleep deprivation', 'Use "Keep it awake" until its sleep need passes 120%.', 200),
    ('serenade', 'Serenade', 'Bring in a male: his song reaches her hearing and startles her into a jump.', 150),
    ('bad_company', 'Bad company', 'In Brain mode, pair cVA with punishment dopamine, then bring in a male: she steers away from him.', 250),
    ('sated', 'Full up', 'Feed it until it is full: a sated fly\'s sugar neurons barely answer and it stops eating.', 250),
]
# optogenetics: real neuron groups the player can switch on or silence (Brain mode)
STIM = [  # key, label, neuron types (or prefix*), what it is
    ('sugar_n', 'Sugar taste neurons', ['LB3c'], 'senses'),
    ('bitter_n', 'Bitter taste neurons', BITTER, 'senses'),
    ('loom_n', 'Looming detectors (LPLC2)', ['LPLC2'], 'senses'),
    ('fruity_n', 'Fruity smell receptors', FRUITY, 'senses'),
    ('musty_n', 'Musty smell receptors', MUSTY, 'senses'),
    ('touch_n', 'Head touch bristles', TOUCH, 'senses'),
    ('heat_n', 'Heat sensors (antenna, VP2)', ['TRN_VP2'], 'temperature & air'),
    ('cold_n', 'Cold sensors (antenna, VP3)', ['TRN_VP3a', 'TRN_VP3b'], 'temperature & air'),
    ('moist_n', 'Moist-air sensors (VP5)', ['HRN_VP5'], 'temperature & air'),
    ('dry_n', 'Dry-air sensors (VP4)', ['HRN_VP4'], 'temperature & air'),
    ('sound_n', 'Hearing (Johnston organ A, B)', ['JO-A*', 'JO-B*'], 'temperature & air'),
    ('wind_n', 'Wind and gravity (Johnston organ C, D, E)', ['JO-C*', 'JO-D*', 'JO-E*'], 'temperature & air'),
    ('light_n', 'Photoreceptors R1-6 (motion, brightness)', ['R1-6'], 'eyes'),
    ('colour_n', 'Photoreceptors R7, R8 (colour, UV)', ['R7', 'R8'], 'eyes'),
    ('co2_n', 'CO2 receptors (stress smell)', ['ORN_V'], 'smells'),
    ('geosmin_n', 'Geosmin receptors (mould, toxic)', ['ORN_DA2'], 'smells'),
    ('cva_n', 'cVA receptors (male pheromone)', CVA, 'smells'),
    ('vinegar_n', 'Acid receptors (vinegar)', VINEGAR, 'smells'),
    ('reward', 'Reward dopamine (PAM)', ['PAM*'], 'teaching'),
    ('punish', 'Punishment dopamine (PPL1)', ['PPL1*'], 'teaching'),
    ('mn9', 'Feeding motor neuron (MN9)', ['MN9'], 'decisions'),
    ('gf', 'Escape neuron (giant fiber)', ['DNp01'], 'decisions'),
    ('mdn', 'Moonwalker neurons (MDN): walk backward', ['MDN'], 'decisions'),
    ('dnp09', 'Forward walking (DNp09)', ['DNp09'], 'decisions'),
    ('dna02_l', 'Steering, left DNa02', ['DNa02@left'], 'decisions'),
    ('dna02_r', 'Steering, right DNa02', ['DNa02@right'], 'decisions'),
]
TEACHING = ('reward', 'punish')
# drugs: whole-brain changes, as multipliers on excitatory synapses, inhibitory synapses and sensory drive
DRUGS = [  # key, label, excitation, inhibition, sensory gain, what it does
    ('picrotoxin', 'Picrotoxin, low dose', 1.0, 0.5, 1.0,
     'blocks half of all inhibition (GABA-A and glutamate-gated chloride channels): responses spread further'),
    ('seizure', 'Picrotoxin, seizure dose', 1.0, 0.2, 1.0,
     'blocks 80% of inhibition: activity floods the brain. Heavy: the simulation runs about 20x slower'),
    ('alcohol', 'Alcohol', 0.75, 1.3, 1.0, 'weaker excitation, stronger inhibition (approximation)'),
    ('octopamine', 'Octopamine', 1.1, 1.0, 1.6, 'arousal: senses hit harder (approximation)'),
]
# region lesions: whole populations silenced at once
LESIONS = [  # key, label
    ('mb', 'Mushroom bodies (all Kenyon cells)'),
    ('dan', 'All dopamine neurons'),
    ('cx', 'Central complex (navigation)'),
    ('optic_l', 'Left optic lobe'),
    ('optic_r', 'Right optic lobe'),
]
MAX_PINS, RASTER_MAX = 6, 48
# sleep and clock neurons, driven by the sleep layer and the time of day (the molecular clock and the
# biochemistry of sleep need are not in the wiring, so these are driven from outside)
SLEEP_DRIVE = ['ER5']                                     # R2 ring neurons: activity rises with sleep need
MORNING = ['s-LNv_a', 's-LNv_b', 'l-LNv']                 # morning cells, most active around dawn
EVENING = ['LNd_a', 'LNd_b', 'LNd_c']                     # evening cells, most active around dusk
# what its brain is telling its body: descending and motor neurons read out every step
COMMANDS = [('feed', 'MN9', 'eat (MN9)'), ('escape', 'DNp01', 'escape (giant fiber)'), ('back', 'MDN', 'backward (MDN)'),
            ('fwd', 'DNp09', 'forward (DNp09)'), ('left', 'DNa02@left', 'steer left (DNa02 L)'),
            ('right', 'DNa02@right', 'steer right (DNa02 R)'), ('thermo', 'DNb05', 'heat/humidity (DNb05)')]
REGIONS = ['optic', 'central', 'sensory', 'visual_projection', 'ascending', 'descending', 'sensory_ascending',
           'visual_centrifugal', 'motor', 'endocrine', 'other']


# How strongly what its eyes see drives the brain. The eye model was tuned on the dim arena; the lit, high-contrast
# bedroom at full strength drives its escape neuron from a still view. Calibration knob: raise it for jumpier eyes.
EYE_GAIN = float(os.environ.get('FLY_EYE_GAIN', 0.3))


class Sim:
    def __init__(self, brain, eyes=None):
        self.b, self.world = brain, room.world()
        self.eyes, self.sight, self.eye_job, self.eye_hz = eyes, None, None, None    # vision.Eyes: Godot sends what each eye sees
        self.vision = eyes is not None
        self.pool = ThreadPoolExecutor(1)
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
        self.stim_idx = {k: np.concatenate([self.idx(t) for t in ts]) for k, ts in self.stim_types.items()}
        self.cmd_idx = {k: self.idx(t) for k, t, _ in COMMANDS}
        self.cat[np.concatenate(list(self.cmd_idx.values()))] = 12
        for k in STIM:                                               # stimulated senses light up as senses
            if k[3] in ('temperature & air', 'eyes', 'smells'):
                self.cat[self.stim_idx[k[0]]] = 6
        self.nt, self.cls = annotation(brain.ids, 'top_nt'), annotation(brain.ids, 'cell_class')
        self.rates = np.zeros(brain.n)
        self.drug = {k: False for k, *_ in DRUGS}
        self.lesion = {k: False for k, _ in LESIONS}
        self.pins, self.rec = [], deque(maxlen=6000)            # recording electrodes; 5 minutes of history
        self.stim = {k: 'off' for k, *_ in STIM}               # off | on | silenced
        self.log = deque(maxlen=7)
        self.was = {'eating': False, 'teach': (0.0, 0.0)}
        regions = super_classes(brain.ids)
        self.region = np.array([REGIONS.index(r) if r in REGIONS else len(REGIONS) - 1 for r in regions], np.int8)
        optic = self.region == REGIONS.index('optic')
        kc = np.array([str(l).startswith('KC') for l in brain.label])
        self.lesion_idx = {'mb': np.flatnonzero(kc), 'dan': np.flatnonzero(self.nt == 'dopamine'),
                           'cx': np.flatnonzero(self.cls == 'CX'),
                           'optic_l': np.flatnonzero(optic & (brain.side == 'left')),
                           'optic_r': np.flatnonzero(optic & (brain.side == 'right'))}
        drive = [t.split('@')[0] for k, ts in self.stim_types.items() if k not in TEACHING for t in ts]
        brain.live_start(list(dict.fromkeys(SENSOR_TYPES + drive + MALE_SMELLS + SLEEP_DRIVE + MORNING + EVENING
                                            + (eyes.types if eyes else []))))
        if eyes:
            slot = {int(t): k for k, t in enumerate(brain.targets)}
            self.eye_slots = np.array([slot[int(c)] for c in eyes.cells])

    def idx(self, t):
        """Neurons of a type; 'TYPE@left' / 'TYPE@right' for one side."""
        t, _, side = t.partition('@')
        ix = self.b.groups.get(t, np.array([], np.int64))
        return ix[self.b.side[ix] == side] if side else ix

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
            elif name == 'male':
                w.bring_male()
                self.note_event('a male arrives and courts her' if w.male else 'the male leaves')
            elif name == 'awake':
                w.keep_awake = not w.keep_awake
            elif name == 'pause':
                self.paused = not self.paused
        elif cmd == 'eyes' and self.eyes:                              # one picture per eye, 8-bit grey
            h, wd = int(c['h']), int(c['w'])
            self.sight = [np.frombuffer(base64.b64decode(c[k]), np.uint8).reshape(h, wd) / 255.0 for k in ('l', 'r')]
        elif cmd == 'vision' and self.eyes:
            self.vision = not self.vision
            self.eye_hz = None
            self.note_event('Eyes open: the optic lobes see the arena.' if self.vision else
                            'Eyes closed: no light reaches the optic lobes.')
        elif cmd == 'scene' and name in SCENE_NOTE:
            w.scene(name)
            self.note = SCENE_NOTE[name]
        elif cmd == 'place':
            w.place(int(c['x']), int(c['y']), c.get('kind', 'rock'), int(c.get('level', 0)))
        elif cmd == 'move':
            w.move(int(c.get('dx', 0)), int(c.get('dy', 0)))
        elif cmd == 'stim' and name in self.stim:
            mode = c.get('mode', 'on')
            new = 'off' if self.stim[name] == mode else mode           # pressing the same mode again turns it off
            if hasattr(self.b, 'silence_idx') and name not in TEACHING:
                self.b.silence_idx(self.stim_idx[name], new == 'silenced')
            self.stim[name] = new
            label = next(l for k, l, *_ in STIM if k == name)
            self.note_event({'on': f'you switched on: {label}', 'silenced': f'you silenced: {label}',
                             'off': f'back to normal: {label}'}[new])
        elif cmd == 'drug' and name in self.drug:
            self.drug[name] = not self.drug[name]
            ge, gi, gs = 1.0, 1.0, 1.0
            for k, label, e, i, s, _ in DRUGS:
                if self.drug[k]:
                    ge, gi, gs = ge * e, gi * i, gs * s
            if hasattr(self.b, 'gain'):
                self.b.gain[:] = (ge, gi)
                self.b.input_gain = gs
            label, what = next((l, w) for k, l, *_, w in DRUGS if k == name)
            self.note_event(f'{label} {"given" if self.drug[name] else "washed out"}: {what}')
        elif cmd == 'lesion_region' and name in self.lesion and hasattr(self.b, 'silence_idx'):
            self.lesion[name] = not self.lesion[name]
            self.b.silence_idx(self.lesion_idx[name], self.lesion[name])
            label = dict(LESIONS)[name]
            self.note_event(f'{"lesioned" if self.lesion[name] else "restored"}: {label} '
                            f'({len(self.lesion_idx[name]):,} neurons)')
        elif cmd == 'pin':
            i = int(c['i'])
            if i in self.pins:
                self.pins.remove(i)
            elif len(self.pins) < MAX_PINS:
                self.pins.append(i)
            return self.inspect(i)
        elif cmd == 'export':
            return self.export()
        elif cmd == 'inspect':
            return self.inspect(int(c['i']))
        elif cmd == 'lesion' and hasattr(self.b, 'silence_idx'):         # silence one neuron, or bring it back
            i = int(c['i'])
            on = i not in getattr(self.b, 'muted', {})
            self.b.silence_idx([i], on)
            self.note_event(f'{"you silenced" if on else "you restored"} one neuron: {self.b.label[i]}')
            return self.inspect(i)

    def export(self):
        """Write the recording to recordings/*.csv: time, then one column of firing rate per electrode."""
        if not self.rec:
            self.note_event('nothing recorded yet: pin a neuron first')
            return None
        cols = list(dict.fromkeys(i for _, row in self.rec for i in row))
        os.makedirs('recordings', exist_ok=True)
        path = os.path.join('recordings', time.strftime('rec_%Y%m%d_%H%M%S.csv'))
        with open(path, 'w', newline='') as f:
            out = csv.writer(f)
            out.writerow(['time_s'] + [f'{self.b.label[i]}_{self.b.ids[i]}_Hz' for i in cols])
            for t, row in self.rec:
                out.writerow([f'{t:.2f}'] + [row.get(i, '') for i in cols])
        self.note_event(f'saved {len(self.rec)} samples to {path}')
        return None

    def inspect(self, i):
        """Who one neuron is, how fast it fires now, and its strongest partners in the wiring."""
        b = self.b
        def top(partners, w):
            tot, sign = {}, {}
            for lab, x in zip(b.label[partners], w):
                tot[lab] = tot.get(lab, 0.0) + abs(x)
                sign[lab] = sign.get(lab, 0.0) + x
            best = sorted(tot, key=tot.get, reverse=True)[:6]
            return [[str(l), int(round(tot[l] / W_SYN)), 'excites' if sign[l] > 0 else 'inhibits'] for l in best]
        out = slice(b.ptr[i], b.ptr[i + 1])
        into = np.flatnonzero(b.post == i)
        pre = np.searchsorted(b.ptr, into, 'right') - 1
        return {'type': 'neuron', 'i': i, 'id': str(b.ids[i]), 'label': str(b.label[i]),
                'region': REGIONS[self.region[i]], 'class': str(self.cls[i]), 'side': str(b.side[i]),
                'nt': str(self.nt[i]), 'rate': round(float(self.rates[i])), 'silenced': i in getattr(b, 'muted', {}),
                'pinned': i in self.pins,
                'n_out': int(round(np.abs(b.w0[out]).sum() / W_SYN)), 'n_in': int(round(np.abs(b.w0[into]).sum() / W_SYN)),
                'out': top(b.post[out], b.w0[out]), 'in': top(pre, b.w0[into])}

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
        senses = {}
        for t, hz in w.senses().items():                                  # 'JO-A*' -> every JO-A type
            for x in (self.stim_types.get('sound_n', []) if t.endswith('*') else [t]):
                if not t.endswith('*') or x.startswith(t[:-1]):
                    senses[x] = hz
        senses['ER5'] = 150.0 * min(1.0, w.pressure)
        peak = lambda h: 120.0 * max(0.0, math.cos((w.clock - h) / 24 * 2 * math.pi)) ** 6
        for t in MORNING:
            senses[t] = peak(6.0)
        for t in EVENING:
            senses[t] = peak(19.0)
        for k, mode in self.stim.items():
            if k in TEACHING:
                continue
            for t in self.stim_types[k]:
                if mode == 'on':
                    senses[t] = 150.0
                elif mode == 'silenced':
                    senses.pop(t, None)
        if self.eye_job is not None:                                       # last step's pictures, seen while the brain ran
            hz = self.eye_job.result()
            self.eye_hz = hz if hz is not None and self.vision else self.eye_hz
            self.eye_job = None
        if self.vision and self.sight is not None:
            self.eye_job = self.pool.submit(self.eyes.step, *self.sight, CHUNK_MS / 1000)
        # efference copy: real flies discount the visual rush their own flight makes; here its eyes reach the brain
        # only when it isn't flying or just landed (and not in the first second, while the view settles)
        # (faded back in over a few seconds: switching the whole visual field on at once startles it like a flash)
        own_motion = w.flight is not None or w.escaped > 0
        self.eye_gain = max(0.0, min(EYE_GAIN, getattr(self, 'eye_gain', 0.0) + (-0.25 if own_motion else 0.006)))
        extra = ((self.eye_slots, self.eye_hz * self.eye_gain)
                 if self.vision and self.eye_hz is not None and self.eye_gain > 0 else None)
        rates = b.live_step(senses, CHUNK_MS, *teach, extra=extra)
        self.rates = rates
        if self.pins:
            self.rec.append((self.t, {i: round(float(rates[i])) for i in self.pins}))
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
        cmds = {k: float(rates[ix].mean()) if len(ix) else 0.0 for k, ix in self.cmd_idx.items()}
        cmds['feed'], cmds['escape'] = eat, run
        self.song = w.singing()                                          # before she can jump away from it
        events = w.react(eat, run, sense['touch'], self.hurt, self.values,
                         {'back': cmds['back'], 'fwd': cmds['fwd'], 'turn': cmds['left'] - cmds['right']})
        self.budget += (CHUNK_MS / 1000) / SPEEDS[self.speed][1]   # walking steps between brain updates
        while self.budget >= 1:
            w.step()
            self.budget -= 1
        new = self.check_missions(events, eat)
        self.brain_events(events, eat, teach, new)
        lit = np.flatnonzero(rates > 0)
        lit = lit[np.argsort(-rates[lit])][:2500]
        for k in ('reward', 'punish'):                                   # dopamine stimulation shows on the brain
            if teach[0 if k == 'reward' else 1]:
                lit = np.concatenate([lit, self.stim_idx[k]])
        return {
            'type': 'state', 't': round(self.t, 2), 'slow': round(self.slow, 2), 'paused': self.paused,
            'fly': list(w.fly), 'heading': w.heading, 'flying': w.flight is not None, 'where': w.place_name(),
            'air': [round(w.flight['x'], 1), round(w.flight['y'], 1), round(w.flight['z'], 1), round(w.flight['ang'], 3)]
                   if w.flight else [*w.fly, w.ground(), 0.0], 'doing': w.doing, 'eating': w.eating,
            'escaped': w.escaped, 'mouth': w.mouth_blocked, 'walking': w.walking, 'speed': SPEEDS[self.speed][0],
            'shadow': -1.0 if w.shadow is None else round(w.loom(), 2), 'keep': w.keep_scaring,
            'vision': self.vision if self.eyes else None,
            'eat': round(eat), 'run': round(run), 'joy': round(self.joy, 3), 'hurt': round(self.hurt, 3),
            'frus': round(w.frustration, 3), 'gave_up': bool(w.gave_up),
            'values': {k: round(x, 3) for k, x in self.values.items()}, 'teach': list(teach),
            'senses': {k: round(x) for k, x in sense.items()}, 'firing': int(len(lit)),
            'items': [[x, y, v[0], v[1], w.ground(v[2] if len(v) > 2 else 0)] for (x, y), v in w.items.items()],
            'glass': [list(p) for p in w.glass], 'rocks': [list(p) for p in w.rocks],
            'temps': [[x, y, k] for (x, y), k in w.temps.items()],
            'smells': [[x, y, k] for (x, y), k in w.smells.items()],
            'why': self.explain(eat, run), 'events': events, 'new_missions': new, 'score': self.score,
            'missions': [[m, title, how, pts, m in self.done] for m, title, how, pts in MISSIONS],
            'lit': lit.tolist(), 'probing': w.probing, 'stims': self.stim, 'log': list(self.log),
            'hunger': round(w.hunger, 3), 'clock': round(w.clock, 2), 'day': w.day, 'night': w.night(),
            'asleep': w.asleep, 'sleep': round(w.pressure, 3), 'keep_awake': w.keep_awake,
            'male': [*w.male['pos'], w.male['heading'], w.singing() > 0, w.ground(w.male['level'])] if w.male else [], 'motor': w.motor or '', 'turning': w.turning or '',
            'cmds': [[label, round(cmds[k])] for k, _, label in COMMANDS],
            'drugs': self.drug, 'lesions': self.lesion,
            'rec': [[i, str(b.label[i]), round(float(rates[i]))] for i in self.pins], 'raster': self.raster(rates),
        }

    def raster(self, rates):
        """Which cells of the last pinned neuron's type fired in this 50 ms: one character per cell."""
        if not self.pins:
            return {}
        t = self.b.label[self.pins[-1]]
        ix = self.b.groups.get(t, np.array([self.pins[-1]]))[:RASTER_MAX]
        return {'type': str(t), 'n': int(len(self.b.groups.get(t, ix))), 'spk': ''.join('1' if rates[i] > 0 else '0' for i in ix)}

    def check_missions(self, events, eat):
        w, got = self.world, []
        tastes = set(w.contact())
        self.veto_run = self.veto_run + 1 if {'sugar', 'bitter'} <= tastes and eat < FEED_HZ else 0
        full = 'sugar' in tastes and w.hunger < 0.25 and eat < FEED_HZ and not w.mouth_blocked
        self.sated_run = self.__dict__.get('sated_run', 0) + 1 if full else 0
        hit = {
            'feed': w.eaten >= 10, 'scare': 'escape' in events, 'bliss': self.joy >= 0.9,
            'veto': self.veto_run >= 6, 'give_up': 'gave_up' in events,
            'learn_bad': self.values.get('musty', 0) <= -0.2, 'avoid': 'avoid_smell' in events,
            'learn_good': self.values.get('fruity', 0) >= 0.3,
            'opto_jump': 'escape' in events and self.stim['gf'] == 'on' and w.shadow is None,
            'opto_mouth': self.stim['sugar_n'] == 'on' and w.probing and not w.contact(),
            'false_memory': self.values.get('musty', 0) >= 0.2,
            'moonwalk': w.motor == 'back' and self.stim['mdn'] == 'on',
            'circle': w.turns >= 8,
            'sleep': w.asleep, 'deprive': w.pressure >= 1.2,
            'serenade': 'escape' in events and self.song > 0 and w.shadow is None and self.stim['gf'] != 'on',
            'sated': self.sated_run >= 5,                         # tasted the sugar and turned it down
            'bad_company': w.male is not None and w.doing.startswith("avoiding the male's cVA"),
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
        if 'fell_asleep' in events:
            self.note_event(f'fell asleep (sleep need {100 * w.pressure:.0f}%)')
        if 'woke' in events:
            self.note_event('woke up')
        if 'escape' in events and self.song:
            self.note_event('his song drove her escape neuron')
        if 'back' in events:
            self.note_event('MDN fired: it walks backward')
        if 'fwd' in events:
            self.note_event('DNp09 fired: it walks forward')
        if w.turning:
            self.note_event(f'DNa02 imbalance: it turns {w.turning}')
        if w.hunger >= 0.95:
            self.note_event('it is starving')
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
        if w.asleep:
            out.append(f'It is asleep: sleeping flies respond less, so its senses reach the brain at 30%. Sleep need '
                       f'{100 * w.pressure:.0f}%, falling. (Sleep is an added layer; its R2 sleep-drive neurons glow with it.)')
        elif w.pressure > 1.0:
            out.append(f'It is sleep-deprived (sleep need {100 * w.pressure:.0f}%): sluggish, and its senses are dulled.')
        if w.male is not None:
            out.append('A male is courting her (scripted). His wing song reaches her hearing organ and his cVA pheromone '
                       'her antenna. In this model the song excites her escape neuron; her courtship-decision neurons '
                       '(pC1) stay quiet.' if w.singing() else 'A male is following her (scripted).')
        if w.motor == 'back':
            out.append('Its moonwalker neurons (MDN) fire: in real flies they reverse the legs and it backs away.')
        elif w.motor == 'fwd':
            out.append('DNp09 fires: in real flies this descending neuron starts forward walking.')
        if w.turning:
            out.append(f'Its {w.turning} DNa02 fires harder than the other: real flies turn toward the stronger side.')
        if 'sugar' in tastes and w.hunger < 0.3:
            out.append(f'It is full (hunger {100 * w.hunger:.0f}%): a sated fly\'s sugar neurons barely answer.')
        elif w.hunger > 0.9:
            out.append('It is starving: hunger makes its sugar neurons more sensitive and bitter ones less.')
        felt = [f'{kind} on its {"left" if l > r + 0.05 else "right" if r > l + 0.05 else "both"} '
                f'antenna{"e" if abs(l - r) <= 0.05 else ""}' for kind, (l, r) in w.temp_levels().items()]
        if felt:
            out.append(f'It feels {" and ".join(felt)}: temperature receptors reach DNb05, but in this model nothing '
                       'leads from there to its legs.')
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
    s.command({'cmd': 'stim', 'name': 'mn9', 'mode': 'silenced'})     # back to normal
    s.command({'cmd': 'scene', 'name': 'roam'})
    s.command({'cmd': 'stim', 'name': 'mdn', 'mode': 'on'})
    for _ in range(10):
        st = s.step()
    assert 'moonwalk' in s.done, ('moonwalk', st['cmds'])
    s.command({'cmd': 'stim', 'name': 'mdn', 'mode': 'on'})
    s.command({'cmd': 'stim', 'name': 'dna02_l', 'mode': 'on'})
    for _ in range(40):
        st = s.step()
    assert 'circle' in s.done, ('circle', st['cmds'], s.world.turns)
    s.command({'cmd': 'stim', 'name': 'dna02_l', 'mode': 'on'})
    s.command({'cmd': 'scene', 'name': 'roam'})
    s.world.hunger = 0.05                                             # a full fly on sugar
    s.command({'cmd': 'action', 'name': 'sugar'})
    for _ in range(30):
        st = s.step()
    print('full fly on sugar: MN9', st['eat'], 'Hz, eating', st['eating'])
    s.command({'cmd': 'scene', 'name': 'roam'})
    fx, fy = s.world.fly
    s.world.heading = 0                                               # facing east: north (y - 1) is its left
    s.command({'cmd': 'place', 'x': fx, 'y': fy - 2, 'kind': 'heat'})
    s.world.walking = False
    for _ in range(10):
        st = s.step()
    l = s.rates[s.idx('TRN_VP2@left')].mean()
    r = s.rates[s.idx('TRN_VP2@right')].mean()
    lv = s.world.temp_levels()['heat']                               # it may have moved: check against what it feels now
    assert (l > r) == (lv[0] > lv[1]) and st['temps'], ('heat side', l, r, lv, st['run'], s.world.fly)
    print(f'heat on its left: VP2 left {l:.0f} Hz, right {r:.0f} Hz;', dict(st['cmds'])['heat/humidity (DNb05)'], 'Hz DNb05')
    info = s.inspect(int(s.b.groups['MN9'][0]))
    assert info['label'] == 'MN9' and info['in'], info
    print('inspect MN9:', info['nt'], info['class'], 'inputs', info['in'][:3])
    # sleep: keep it awake past 120%, then let it sleep
    s.command({'cmd': 'scene', 'name': 'roam'})
    s.world.walking = False
    s.world.pressure = 1.19
    s.command({'cmd': 'action', 'name': 'awake'})
    for _ in range(40):
        st = s.step()
    assert 'deprive' in s.done and not st['asleep'], ('deprive', st['sleep'], st['doing'])
    s.command({'cmd': 'action', 'name': 'awake'})
    for _ in range(40):
        st = s.step()
    assert 'sleep' in s.done and st['asleep'], ('sleep', st['sleep'], st['doing'])
    s.world.asleep, s.world.pressure = False, 0.2
    # the male: his song reaches her hearing organ
    s.command({'cmd': 'action', 'name': 'male'})
    jo = 0.0
    for _ in range(10):
        s.world.male['pos'] = (s.world.fly[0] + 1, s.world.fly[1])     # right beside her (she may jump away)
        st = s.step()
        jo = max(jo, max(b.type_rate(s.rates, t) for t in s.stim_types['sound_n']))
    print('male singing:', st['male'], 'hearing organ', round(jo), 'Hz, escape', st['run'], 'Hz')
    assert st['male'] and jo > 0, (st['male'], jo)
    print('serenade mission:', 'serenade' in s.done)
    s.command({'cmd': 'action', 'name': 'male'})
    # drugs: picrotoxin removes most inhibition, so the same stimulus spreads much further
    s.command({'cmd': 'scene', 'name': 'roam'})
    s.world.walking = False
    s.command({'cmd': 'stim', 'name': 'sugar_n', 'mode': 'on'})
    calm = np.mean([(s.step(), int((s.rates > 0).sum()))[1] for _ in range(10)])
    s.command({'cmd': 'drug', 'name': 'seizure'})
    t0 = time.perf_counter()
    wild = np.mean([(s.step(), int((s.rates > 0).sum()))[1] for _ in range(10)])
    print(f'picrotoxin: {calm:.0f} -> {wild:.0f} neurons firing per 50 ms; {(time.perf_counter() - t0) / 10 * 1000:.0f} ms per step')
    assert wild > 1.5 * calm, (calm, wild)
    s.command({'cmd': 'drug', 'name': 'seizure'})
    s.command({'cmd': 'stim', 'name': 'sugar_n', 'mode': 'on'})
    # lesion: no Kenyon cells, no learning
    s.b.forget()
    s.command({'cmd': 'lesion_region', 'name': 'mb'})
    s.command({'cmd': 'stim', 'name': 'fruity_n', 'mode': 'on'})
    s.command({'cmd': 'stim', 'name': 'reward', 'mode': 'on'})
    for _ in range(20):
        st = s.step()
    assert abs(st['values'].get('fruity', 0)) < 0.05, ('learned without a mushroom body', st['values'])
    s.command({'cmd': 'lesion_region', 'name': 'mb'})
    s.command({'cmd': 'stim', 'name': 'reward', 'mode': 'on'})
    s.command({'cmd': 'stim', 'name': 'fruity_n', 'mode': 'on'})
    # the new smells: vinegar paired with reward is learned as good, and only vinegar
    s.b.forget()
    s.command({'cmd': 'stim', 'name': 'vinegar_n', 'mode': 'on'})
    s.command({'cmd': 'stim', 'name': 'reward', 'mode': 'on'})
    for _ in range(20):
        st = s.step()
    print('learned values after vinegar + reward:', st['values'])
    v = st['values']                                  # fruity shares 17 Kenyon cells with vinegar, so it generalises a bit
    assert v['vinegar'] >= 0.2 and v['vinegar'] > 3 * max(abs(v['musty']), abs(v['cva'])), v
    s.command({'cmd': 'stim', 'name': 'reward', 'mode': 'on'})
    s.command({'cmd': 'stim', 'name': 'vinegar_n', 'mode': 'on'})
    s.b.forget()
    # recording
    s.command({'cmd': 'pin', 'i': int(s.b.groups['MN9'][0])})
    for _ in range(5):
        st = s.step()
    assert st['rec'] and st['raster']['spk'], st['rec']
    print('recording:', st['rec'], st['raster'])
    print('log:', st['log'][:4])
    print('sim OK: missions', sorted(s.done), 'score', s.score, 'state keys', len(st))


if __name__ == '__main__':
    self_check()
