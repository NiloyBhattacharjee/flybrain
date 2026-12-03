"""The fly, its little world, and the live screen.  Run the app with:  python fly.py

The fly walks around on its own (a simple built-in walking pattern: this model is the brain
only, there is no leg circuitry), and its real brain decides when to override that:
  EAT   feeding neuron MN9 fires while food touches it      -> it stops and eats
  RUN   escape neuron DNp01 (giant fiber) fires              -> it jumps away
  PAIN  its pain circuits light up (it stepped on bitter)    -> it turns away
  TOUCH its head-bristle touch neurons fire (it bumped into something) -> it backs off
What it senses drives real sensory neurons: taste LB3c/LB1a-d/LB3d/LB3a, touch BM_*, looming LPLC2.
Pleasure/pain = neurons that respond only to good / only to bad things (see valence.py).
Smell and heat are left out: in this model they set off a runaway in the antennal lobe.

python lab.py   tests the world rules without loading the brain
"""
import math
import random
import threading
import time
from collections import deque

import numpy as np
from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widget import Widget
from textual.widgets import Button, Footer, Static

import valence
from brainmap import BrainMap, VOID, AMBER, BONE, DIM, BLOOD, PINK, RED, GREEN, YELLOW, RAINBOW

BITTER = ['LB1a', 'LB1b', 'LB1c', 'LB1d']
TOUCH = ['BM_Ant', 'BM_Fr', 'BM_FrOr', 'BM_Hau']
FRUITY = ['ORN_DM1', 'ORN_DM2', 'ORN_DM3', 'ORN_VA2', 'ORN_DM4']     # fruit-ester receptors
MUSTY = ['ORN_DL5', 'ORN_DC1', 'ORN_VM7d', 'ORN_VM7v', 'ORN_DL1']    # a different set: no Kenyon-cell overlap
VINEGAR = ['ORN_DP1m', 'ORN_DC4']                                    # acid receptors
CVA = ['ORN_DA1']                                                    # the male pheromone cVA
# smells it can learn. CO2 (ORN_V) and geosmin (ORN_DA2) are left out on purpose: in this connectome they
# reach ~1 and 0 Kenyon cells, so the mushroom body cannot learn them (in real flies they are innate alarms)
ODOR_ORNS = {'fruity': FRUITY, 'musty': MUSTY, 'vinegar': VINEGAR, 'cva': CVA}
ODOR_OF = {'sugar': 'fruity', 'bitter': 'musty'}                      # sugar smells fruity, poison smells musty
ODOR_NAME = {'cva': "male's cVA"}
SMELL_HZ, SMELL_RANGE, SMELL_MIN = 90, 3.0, 0.06                     # receptor rate at the source; fall-off in cells
LEARNED_TURN = 0.12                                                  # how strong a memory must be to steer it
SENSOR_TYPES = ['LB3c', 'LB3d', 'LB3a', 'LPLC2'] + BITTER + TOUCH + FRUITY + MUSTY + VINEGAR
CYAN, BLUE = '#00e5ff', '#3d8bff'
FOOD_COLOUR = {'sugar': AMBER, 'salt': '#ffd60a', 'bitter': RED, 'water': BLUE}
FOOD = {  # kind -> (taste neuron types, icon, floor colour)
    'sugar': (['LB3c'], '▓▓', '#4a2600'),
    'salt': (['LB3d'], '▓▓', '#3a3300'),
    'bitter': (BITTER, '▓▓', '#4a0018'),
    'water': (['LB3a'], '≈≈', '#002a5a'),
}
CHUNK_MS = 50
FOOD_UNITS = 80             # bites in a food pile (one bite per 50 ms of eating)
FEED_HZ, ESCAPE_HZ, TOUCH_HZ, PAIN_AVOID = 20, 60, 30, 0.25
# frustration (an added layer on top of the connectome model; per 50 ms brain update)
FRUSTRATE_BLOCKED, FRUSTRATE_BUMP, CALM_EATING, CALM_DECAY = 0.012, 0.08, 0.03, 0.995
GIVE_UP_AT, GIVE_UP_FOR = 0.8, 80       # gives up at 80% and ignores food for 4 s
ATTENTION_LOSS = 0.6                    # at 100% frustration its taste input is cut by 60%
STIM_HZ = 150
# heat lamps and cold spots: felt by the antenna's temperature receptors, more on the side facing them
TEMP_TYPES = {'heat': ['TRN_VP2'], 'cold': ['TRN_VP3a', 'TRN_VP3b']}
TEMP_RANGE = 4.0                                                      # fall-off in cells
# sleep (an added layer: the wiring alone does not produce sleep). A day lasts 4 minutes.
CLOCK_PER_CHUNK = 24 / (240 * 20)                                     # hours per 50 ms
SLEEP_RISE, SLEEP_FALL = 1 / 3200, 1 / 1600       # need builds over 16 h awake, clears over 8 h asleep
AROUSAL_ASLEEP = 0.3                              # asleep, its senses reach the brain at 30% (higher arousal threshold)
# a courting male (scripted): his wing song reaches her hearing organ, his pheromones her antenna
SONG = ['JO-A*', 'JO-B*']
MALE_SMELLS = ['ORN_DA1', 'ORN_VA1v']             # cVA, and male cuticle smells
SONG_RANGE = 4
# hunger: starved flies' sugar neurons respond more and their bitter neurons less (Inagaki et al. 2012, 2014)
HUNGER_START, HUNGER_RISE, HUNGER_PER_BITE = 0.7, 0.0004, 0.005     # per 50 ms; 0 -> 1 in about 2 minutes
# descending command neurons that drive walking (Bidaye et al. 2014, 2020; Rayshubskiy et al. 2020)
FLY_SPEED = 20                 # cells per 50 ms of flight: 0.8 m/s in the 2 mm-cell bedroom
FLY_TURN = 1 / 600             # radians of course change per Hz of DNa02 left-right difference, per 50 ms
TAKE_OFF_CHANCE = 1 / 2400     # per 50 ms of calm walking where there are places to land: ~2 min (scripted: no take-off neurons)
CMD_HZ, TURN_HZ, TURN_GAIN = 30, 60, 1 / 320   # weak left-only DNa02 drive from smells is a model quirk     # MDN/DNp09 firing to walk; DNa02 left-right difference to steer
HIST = 26
SPEEDS = [('slow', 0.3), ('normal', 0.12), ('fast', 0.05)]   # seconds per walking step
DIRS = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]


class World:
    """The arena, the fly in it, and the rules. No brain, no UI: testable on its own."""

    def __init__(self, w=52, h=24):
        self.w, self.h = w, h
        self.hunger = HUNGER_START
        self.clock, self.day = 8.0, 1    # hours; lights on 06:00-20:00
        self.pressure = 0.2              # sleep need 0..1.5 (over 1 = sleep-deprived)
        self.asleep = False
        self.keep_awake = False
        self.solid = []                  # (x0, y0, x1, y1) cell rectangles, end exclusive: furniture its feet can't cross
        self.surfaces = []               # raised places it can fly to and walk on: {'name', 'z' (cells up), 'rect', 'solid'}
        self.reset()

    def reset(self):
        self.items = {}            # (x, y) -> [kind, amount]; the fly can walk onto food and puddles
        self.glass, self.rocks = set(), set()
        self.temps = {}            # (x, y) -> 'heat' | 'cold'
        self.smells = {}           # (x, y) -> odor: a smell source with no taste (a vinegar drop)
        self.male = None          # {'pos': (x, y), 'heading': k} while a male courts her
        self.fly = (self.w // 2, self.h // 2)
        self.level = 0             # 0 = the floor, k = self.surfaces[k - 1]
        self.flight = None         # while airborne: position, target, arc (see take_off)
        self.heading = 0           # index into DIRS
        self.walking = True
        self.trail = deque(maxlen=24)
        self.free_to_walk = True   # False while the brain is handling something (food, a bump, pain)
        self.hold = 0              # brain updates to stay put after touching something new
        self.steps = 0             # walking steps taken (drives the leg animation)
        self.frustration = 0.0     # 0..1, builds when it wants to eat but can't, or keeps bumping
        self.gave_up = 0           # brain updates left during which it ignores food
        self.mouth_blocked = False
        self.shadow = None         # chunks since the shadow appeared, or None
        self.keep_scaring = False
        self.next_scare = 0
        self.touch = 0             # chunks of touch input left after a bump
        self.eating = False
        self.escaped = 0
        self.eaten = 0
        self.probing = False
        self.motor = None          # 'back' (MDN) or 'fwd' (DNp09) while a walking command neuron fires
        self.turning = None        # 'left' / 'right' while one DNa02 outfires the other
        self.turn_acc = 0.0
        self.turns = 0             # 45-degree turns made by steering in a row
        self.doing = 'standing still'

    # ---- geometry
    def blocked(self, x, y, level=None):
        """Can't stand here, on the floor or on one raised surface (its edge is a drop it won't walk off)."""
        level = self.level if level is None else level
        if self.male is not None and (x, y) == self.male['pos'] and self.male.get('level', 0) == level:
            return True
        inside = lambda r: r[0] <= x < r[2] and r[1] <= y < r[3]
        if level:
            s = self.surfaces[level - 1]
            return not inside(s['rect']) or any(map(inside, s['solid']))
        return (not (0 <= x < self.w and 0 <= y < self.h) or (x, y) in self.glass or (x, y) in self.rocks
                or any(map(inside, self.solid)))

    def ground(self, level=None):
        """Height of the floor or surface, in cells."""
        level = self.level if level is None else level
        return self.surfaces[level - 1]['z'] if level else 0.0

    def here(self, p):
        """The food at p if it is on the surface the fly is on (an item is [kind, amount] or [kind, amount, level])."""
        v = self.items.get(p)
        return v if v is not None and (v[2] if len(v) > 2 else 0) == self.level else None

    def around(self, p=None):
        fx, fy = p or self.fly
        return [(fx + dx, fy + dy) for dx, dy in DIRS]

    def contact(self):
        """Tastes under or right beside it: its feet and mouth."""
        if self.flight:
            return []
        return sorted({self.items[p][0] for p in [self.fly] + self.around() if self.here(p)})

    # ---- the buttons and the drawing tools
    def give(self, kind):
        for p in self.around() + [self.fly]:          # beside it first, so you can see it
            if not self.blocked(*p) and p not in self.items:
                self.items[p] = [kind, FOOD_UNITS, self.level]
                self.taste_pause()
                return True
        return False

    def place(self, x, y, kind, level=0):
        if not (0 <= x < self.w and 0 <= y < self.h) or ((x, y) == self.fly and kind in ('rock', 'glass')):
            return
        if level and (kind in ('rock', 'glass') or self.blocked(x, y, level)):
            return                                     # food goes on a desk or bed; rocks and glass stay on the floor
        self.items.pop((x, y), None)
        self.temps.pop((x, y), None)
        self.smells.pop((x, y), None)
        self.glass.discard((x, y))
        self.rocks.discard((x, y))
        if kind == 'glass':
            self.glass.add((x, y))
        elif kind == 'rock':
            self.rocks.add((x, y))
        elif kind in FOOD:
            self.items[(x, y)] = [kind, FOOD_UNITS, level]
        elif kind in TEMP_TYPES:
            self.temps[(x, y)] = kind
        elif kind in ODOR_ORNS:
            self.smells[(x, y)] = kind

    def take_food(self):
        self.items.clear()

    def glass_in_front(self):
        kinds = [k for k, _ in self.items.values()] or ['sugar']
        self.items.clear()
        self.glass.clear()
        self.walking = False
        fx, fy = self.fly
        for i, kind in enumerate(kinds[:3]):
            if fx + 3 < self.w and 0 <= fy - 1 + i < self.h:
                self.items[(fx + 3, fy - 1 + i)] = [kind, FOOD_UNITS]
        for y in range(max(0, fy - 12), min(self.h, fy + 13)):    # a pane, not a wall across a whole room
            if fx + 2 < self.w:
                self.glass.add((fx + 2, y))
        self.heading = 0

    def scare(self):
        if self.shadow is None:
            self.shadow = 0

    def move(self, dx, dy):
        """Step the fly (by hand or by its walking pattern). Bumping something registers a touch."""
        if self.flight:
            return False
        x, y = self.fly[0] + dx, self.fly[1] + dy
        if self.blocked(x, y):
            self.touch = 3
            return False
        self.trail.append(self.fly)
        self.fly = (x, y)
        self.steps += 1
        return True

    # ---- senses in
    def loom(self):
        return 0.0 if self.shadow is None else min(1.0, (self.shadow + 1) / 8)

    def senses(self):
        rates = {}
        attention = 1 - ATTENTION_LOSS * self.frustration
        gain = {'sugar': attention * (0.35 + 0.65 * self.hunger), 'bitter': 1.0 - 0.5 * self.hunger}
        for kind in self.contact():
            for t in FOOD[kind][0]:
                rates[t] = STIM_HZ * gain.get(kind, attention)
        if self.touch:
            for t in TOUCH:
                rates[t] = STIM_HZ
        if self.shadow is not None:
            rates['LPLC2'] = STIM_HZ * self.loom()
        for odor, c in self.odor_levels().items():
            for t in ODOR_ORNS[odor]:
                rates[t] = SMELL_HZ * c
        for kind, (left, right) in self.temp_levels().items():
            for t in TEMP_TYPES[kind]:
                rates[t + '@left'], rates[t + '@right'] = STIM_HZ * left, STIM_HZ * right
        song = self.singing()
        if song:
            for t in SONG:
                rates[t] = STIM_HZ * song
        if self.male is not None:
            d = self.male_dist()
            for t in MALE_SMELLS:
                rates[t] = SMELL_HZ * math.exp(-d / SMELL_RANGE)
        sleepy = AROUSAL_ASLEEP if self.asleep else 1 - 0.4 * min(1.0, max(0.0, self.pressure - 1.0))
        return {t: hz * sleepy for t, hz in rates.items()}

    def temp_levels(self):
        """How warm / cold each antenna feels (0..1 per side), from the strongest source of each kind."""
        fx, fy = self.fly
        hx, hy = DIRS[self.heading]
        lx, ly = hy, -hx                                               # its left, on a y-down map
        out = {}
        for (x, y), kind in self.temps.items():
            vx, vy = x - fx, y - fy
            d = math.hypot(vx, vy)
            c = math.exp(-d / TEMP_RANGE)
            lat = (vx * lx + vy * ly) / (d * math.hypot(lx, ly)) if d else 0.0
            left, right = c * (0.5 + 0.5 * lat), c * (0.5 - 0.5 * lat)
            old = out.get(kind, (0.0, 0.0))
            out[kind] = (max(old[0], left), max(old[1], right))
        return {k: v for k, v in out.items() if max(v) >= 0.05}

    def odor_spots(self, odor):
        """Every source of one smell: food, smell drops, and the male (he gives off cVA)."""
        spots = [p for p, v in self.items.items() if ODOR_OF.get(v[0]) == odor]
        spots += [p for p, o in self.smells.items() if o == odor]
        if odor == 'cva' and self.male is not None:
            spots.append(self.male['pos'])
        return spots

    def odor_levels(self):
        """How strongly it smells each odor right now (0..1), from the nearest source of each."""
        fx, fy = self.fly
        lv = {o: max((math.exp(-math.hypot(x - fx, y - fy) / SMELL_RANGE) for x, y in self.odor_spots(o)), default=0.0)
              for o in ODOR_ORNS}
        return {o: c for o, c in lv.items() if c >= SMELL_MIN}

    def odor_source(self, odor):
        fx, fy = self.fly
        return min(self.odor_spots(odor), key=lambda p: math.hypot(p[0] - fx, p[1] - fy), default=None)

    def night(self):
        return self.clock >= 20 or self.clock < 6

    def singing(self):
        """How loud the male's song is at her antennae (0..1), or 0 if no male is near."""
        if self.male is None:
            return 0.0
        d = self.male_dist()
        return 0.0 if d > SONG_RANGE else 1.0 - 0.6 * (d - 1) / (SONG_RANGE - 1)

    def male_dist(self):
        m = self.male
        return math.hypot(m['pos'][0] - self.fly[0], m['pos'][1] - self.fly[1], self.ground(m.get('level', 0)) - self.height())

    def bring_male(self):
        if self.male is not None:
            self.male = None
            return
        fx, fy = self.fly
        spots = [(x, y) for x in range(fx - 7, fx + 8) for y in range(fy - 7, fy + 8)
                 if not self.blocked(x, y) and 5 <= max(abs(x - fx), abs(y - fy))]
        if spots:
            self.male = {'pos': random.choice(spots), 'heading': 0, 'level': self.level}

    def male_step(self):
        """The male follows her and faces her, as courting males do (scripted, not simulated)."""
        m = self.male
        if m is None:
            return
        (mx, my), (fx, fy) = m['pos'], self.fly
        dx, dy = (fx > mx) - (fx < mx), (fy > my) - (fy < my)
        if (dx, dy) != (0, 0):
            m['heading'] = DIRS.index((dx, dy))
        if max(abs(fx - mx), abs(fy - my)) > 2 and random.random() < 0.6:
            nx, ny = mx + dx, my + dy
            if self.blocked(nx, ny, m['level']):
                return
            m['pos'] = (nx, ny)

    def teaching(self):
        """Dopamine teaching signal for this moment: (reward, punishment). In real flies taste drives
        reward (PAM) and punishment (PPL1) dopamine cells; in this model that path is too weak, so the
        signal is delivered directly."""
        tastes = self.contact()
        return (1.0 if ('sugar' in tastes or 'salt' in tastes) else 0.0, 1.0 if 'bitter' in tastes else 0.0)

    # ---- decisions out
    def react(self, eat_hz, run_hz, touch_hz=0.0, pain=0.0, values=None, cmd=None):
        """What it does in this 50 ms, given what its brain just decided. Returns events.
        cmd: walking command neurons, {'back': MDN Hz, 'fwd': DNp09 Hz, 'turn': DNa02 left - right Hz}."""
        events = []
        cmd = cmd or {}
        self.hunger = min(1.0, self.hunger + HUNGER_RISE)
        self.touch = max(0, self.touch - 1)
        self.escaped = max(0, self.escaped - 1)
        if self.shadow is not None:
            self.shadow += 1
            if self.shadow > 40:               # the shadow passes if it never fled
                self.shadow = None
        if self.keep_scaring and self.shadow is None:
            self.next_scare -= 1
            if self.next_scare <= 0:
                self.shadow = 0
                self.next_scare = random.randint(30, 45)
        self.clock += CLOCK_PER_CHUNK
        if self.clock >= 24:
            self.clock -= 24
            self.day += 1
        if self.flight:                                  # in the air: its steering neurons bend the course
            turn = cmd.get('turn', 0.0)
            self.turning = None if abs(turn) < TURN_HZ else ('left' if turn > 0 else 'right')
            self.probing = self.eating = False
            if self.fly_step(-turn * FLY_TURN if self.turning else 0.0):
                self.doing = f'landed on the {self.place_name()}'
                self.free_to_walk = True
                return events + ['landed']
            self.doing = f'flying to the {self.place_name(self.flight["to"][2])}' + (
                f', steering {self.turning} (DNa02)' if self.turning else '')
            return events
        self.probing = eat_hz >= FEED_HZ                 # the feeding command reaches its mouth
        if run_hz >= ESCAPE_HZ:                          # the escape neuron fired: it jumps, threat or not
            self.jump()
            self.doing = 'jumping away (escape)'
            self.free_to_walk = True
            if self.asleep:
                self.asleep = False
                events.append('woke')
            return events + ['escape']
        if self.asleep:
            self.pressure = max(0.0, self.pressure - SLEEP_FALL)
            disturbed = self.touch or self.shadow is not None or self.contact() or self.keep_awake or self.singing()
            if disturbed or self.pressure <= (0.05 if self.night() else 0.2):
                self.asleep = False
                events.append('woke')
                self.doing = 'waking up'
            else:
                self.eating, self.probing, self.free_to_walk = False, False, False
                self.doing = 'asleep'
                return events
        else:
            self.pressure = min(1.5, self.pressure + SLEEP_RISE)
            calm = not (self.contact() or self.touch or self.shadow is not None or self.eating or self.escaped
                        or self.singing() or cmd.get('back', 0) >= CMD_HZ or cmd.get('fwd', 0) >= CMD_HZ)
            if calm and self.pressure + (0.25 if self.night() else 0.0) >= 1.0:
                if self.keep_awake:
                    self.touch = 2                                       # a gentle shake, like a deprivation rig
                    self.doing = 'shaken awake (you keep it awake)'
                    return events + ['shaken']
                self.asleep = True
                self.free_to_walk = False
                self.doing = 'falling asleep'
                return events + ['fell_asleep']
        turn = cmd.get('turn', 0.0)
        self.turning = None if abs(turn) < TURN_HZ else ('left' if turn > 0 else 'right')
        if self.turning:
            self.turn_acc += turn * TURN_GAIN
            if abs(self.turn_acc) >= 1:                  # the stronger DNa02 turns it toward its own side
                self.heading = (self.heading + (-1 if self.turn_acc > 0 else 1)) % 8
                self.turn_acc -= 1 if self.turn_acc > 0 else -1
                self.turns += 1
        else:
            self.turn_acc, self.turns = 0.0, 0
        self.motor = 'back' if cmd.get('back', 0) >= CMD_HZ else 'fwd' if cmd.get('fwd', 0) >= CMD_HZ else None
        if self.motor:
            self.eating = False
            self.free_to_walk = True
            self.doing = ('walking backward (moonwalker neurons, MDN)' if self.motor == 'back' else
                          'walking forward (DNp09 command)')
            return events + [self.motor]
        food_here = [p for p in [self.fly] + self.around() if self.here(p) and self.items[p][0] != 'bitter']
        if self.gave_up:
            self.gave_up -= 1
            food_here = []                 # it has given up on food for now
        blocked = eat_hz >= FEED_HZ and bool(food_here) and self.mouth_blocked
        if blocked:
            self.frustration = min(1.0, self.frustration + FRUSTRATE_BLOCKED)
        else:
            self.frustration *= CALM_DECAY
        if blocked and self.frustration >= GIVE_UP_AT:
            self.give_up()
            return events + ['gave_up']
        if food_here and self.mouth_blocked:          # at food it can't eat: it stays and keeps trying
            self.eating = False
            self.doing = 'trying to eat (mouth covered)' if blocked else 'tasting the food (mouth covered)'
            self.free_to_walk = False
            return events
        self.eating = eat_hz >= FEED_HZ and bool(food_here) and not self.mouth_blocked
        if self.eating:
            p = food_here[0]
            if p != self.fly:
                self.heading = DIRS.index((p[0] - self.fly[0], p[1] - self.fly[1]))
            self.items[p][1] -= 1
            self.eaten += 1
            self.hunger = max(0.0, self.hunger - HUNGER_PER_BITE)
            if self.items[p][1] <= 0:
                del self.items[p]
                events.append('finished')
            self.doing = 'eating'
            self.free_to_walk = False
            self.frustration = max(0.0, self.frustration - CALM_EATING)
            return events
        if not self.walking:
            self.doing = 'standing still'
            return events
        if self.hold and self.contact() and not self.gave_up:
            self.hold -= 1             # still tasting: give its brain a moment to decide
            return events
        self.hold = 0
        self.free_to_walk = True
        if pain >= PAIN_AVOID and 'bitter' in self.contact():
            self.flee_bitter()
            self.doing = 'turning away from pain'
            return events + ['avoid']
        if touch_hz >= TOUCH_HZ:
            self.back_off()
            self.frustration = min(1.0, self.frustration + FRUSTRATE_BUMP)
            self.doing = 'backing off an obstacle'
            return events + ['bump']
        if values and not self.contact():                 # what its mushroom body learned about smells
            lv = self.odor_levels()
            if lv:
                odor = max(lv, key=lambda o: lv[o] * abs(values.get(o, 0.0)))
                v = values.get(odor, 0.0)
                if abs(v) >= LEARNED_TURN:
                    self.steer(self.odor_source(odor), toward=v > 0)
                    name = ODOR_NAME.get(odor, odor)
                    self.doing = (f'following the {name} smell (it learned it means food)' if v > 0 else
                                  f'avoiding the {name} smell (it learned it means pain)')
                    return events + ['seek_smell' if v > 0 else 'avoid_smell']
        self.landed = max(0, getattr(self, 'landed', 0) - 1)
        if (self.surfaces and self.free_to_walk and not self.contact() and not self.touch and not self.landed
                and random.random() < TAKE_OFF_CHANCE and self.take_off()):
            self.doing = 'taking off on its own (scripted: the model has no take-off neurons)'
            return events + ['take_off']
        if self.gave_up:
            self.doing = 'walking away (gave up)'
        elif self.probing and not self.contact():
            self.doing = 'reaching out its proboscis at nothing (its brain says eat)'
        elif self.turning:
            self.doing = f'turning {self.turning} (DNa02 steering neuron)'
        elif self.doing not in ('walking',) and not self.contact():
            self.doing = 'walking'
        return events

    def steer(self, target, toward=True):
        """Point its heading at (or away from) a place, preferring directions it can actually walk."""
        if target is None:
            return
        fx, fy = self.fly
        tx, ty = target[0] - fx, target[1] - fy
        sign = 1 if toward else -1
        def score(k):
            dx, dy = DIRS[k]
            free = not self.blocked(fx + dx, fy + dy)
            return sign * (dx * tx + dy * ty) / (math.hypot(dx, dy) * max(math.hypot(tx, ty), 1e-9)) + (0 if free else -5)
        self.heading = max(range(8), key=score)

    def give_up(self):
        """Too frustrated: turn away from the food it can't have and walk off for a while."""
        self.gave_up = GIVE_UP_FOR
        food = [p for p in self.around() if self.here(p)]
        if food:
            fx, fy = self.fly
            away = (fx - food[0][0], fy - food[0][1])
            self.heading = DIRS.index(away) if away in DIRS else (self.heading + 4) % 8
        self.hold = 0
        self.free_to_walk = True
        self.doing = 'giving up (too frustrated)'

    def step(self):
        """One walking step between brain updates. It stops on anything new so the brain can react."""
        if self.flight:
            return False
        if self.motor and not self.escaped:          # a command neuron walks it, even if it was standing
            dx, dy = DIRS[self.heading]
            self.move(*((-dx, -dy) if self.motor == 'back' else (dx, dy)))
            return True
        self.male_step()
        if not (self.walking and self.free_to_walk) or self.escaped or self.asleep:
            return False
        if self.pressure > 1.0 and random.random() < 1.5 * (self.pressure - 1.0):
            return False                                                 # sleep-deprived: sluggish
        before = set(self.contact())
        self.wander()
        if self.doing == 'bumped into something':
            self.free_to_walk = False
        elif set(self.contact()) - before and not (self.gave_up and 'bitter' not in set(self.contact()) - before):
            self.taste_pause()
            self.doing = f'stopping: its feet touch {" and ".join(sorted(set(self.contact()) - before))}'
        return True

    def taste_pause(self):
        self.free_to_walk = False
        self.hold = 4

    def wander(self):
        if random.random() < 0.2 + 0.5 * self.frustration:     # frustrated flies are restless
            self.heading = (self.heading + random.choice((-1, 1))) % 8
        if self.move(*DIRS[self.heading]):
            self.doing = 'walking'
        else:
            self.doing = 'bumped into something'

    def back_off(self):
        dx, dy = DIRS[self.heading]
        self.move(-dx, -dy)
        self.touch = 0
        self.heading = (self.heading + random.choice((3, 4, 5))) % 8

    def flee_bitter(self):
        fx, fy = self.fly
        bad = [p for p in [self.fly] + self.around() if self.here(p) and self.items[p][0] == 'bitter']
        bx = sum(p[0] for p in bad) / len(bad)
        by = sum(p[1] for p in bad) / len(bad)
        best = max(range(8), key=lambda k: (fx + DIRS[k][0] - bx) ** 2 + (fy + DIRS[k][1] - by) ** 2
                   - (100 if self.blocked(fx + DIRS[k][0], fy + DIRS[k][1]) else 0))
        self.heading = best
        self.move(*DIRS[best])

    def place_name(self, level=None):
        level = self.level if level is None else level
        return self.surfaces[level - 1]['name'] if level else 'floor'

    def height(self):
        """How high its body is now, in cells."""
        return self.flight['z'] if self.flight else self.ground()

    def landing(self, px, py):
        """Where it comes down near (px, py): the highest surface under that spot, else the nearest free floor."""
        px, py = int(min(max(px, 0), self.w - 1)), int(min(max(py, 0), self.h - 1))
        for lv in sorted(range(1, len(self.surfaces) + 1), key=lambda k: -self.surfaces[k - 1]['z']):
            if not self.blocked(px, py, lv):
                return px, py, lv
        for r in range(0, 400, 4):
            for dx, dy in [(0, 0)] if r == 0 else [(r, 0), (-r, 0), (0, r), (0, -r), (r, r), (-r, -r), (r, -r), (-r, r)]:
                if not self.blocked(px + dx, py + dy, 0):
                    return px + dx, py + dy, 0
        return (*self.fly, self.level)

    def take_off(self):
        """Fly somewhere else in the room: onto a raised surface or a far spot on the floor."""
        fx, fy = self.fly
        for _ in range(80):
            lv = random.randrange(len(self.surfaces) + 1)
            x0, y0, x1, y1 = self.surfaces[lv - 1]['rect'] if lv else (0, 0, self.w, self.h)
            p = (random.randrange(x0, x1), random.randrange(y0, y1))
            if lv != self.level or math.hypot(p[0] - fx, p[1] - fy) > 150:
                if not self.blocked(*p, lv):
                    break
        else:
            return False
        z0, z1 = self.ground(), self.ground(lv)
        d = math.hypot(p[0] - fx, p[1] - fy)
        self.flight = {'x': float(fx), 'y': float(fy), 'z': z0, 'z0': z0, 'to': (*p, lv), 'done': 0.0,
                       'arc': min(60 + 0.25 * d, 300), 'ang': math.atan2(p[1] - fy, p[0] - fx)}
        self.trail.clear()
        self.eating = self.probing = False
        return True

    def fly_step(self, turn=0.0):
        """50 ms of flight toward its landing spot; a turn (radians) swings that spot round it. True when it lands."""
        f = self.flight
        tx, ty, lv = f['to']
        if turn:
            vx, vy = tx - f['x'], ty - f['y']
            c, s_ = math.cos(turn), math.sin(turn)
            f['to'] = tx, ty, lv = self.landing(f['x'] + vx * c - vy * s_, f['y'] + vx * s_ + vy * c)
        left = math.hypot(tx - f['x'], ty - f['y'])
        if left <= FLY_SPEED:
            self.flight = None
            self.fly, self.level = (tx, ty), lv
            self.escaped = 10                                         # settling after landing (and its eyes ignore it)
            self.landed = 100                                         # 5 s before it takes off again on its own
            self.heading = round(f['ang'] / (math.pi / 4)) % 8      # DIRS run clockwise on a y-down map, like atan2 here
            return True
        f['ang'] = math.atan2(ty - f['y'], tx - f['x'])
        f['x'] += (tx - f['x']) / left * FLY_SPEED
        f['y'] += (ty - f['y']) / left * FLY_SPEED
        f['done'] += FLY_SPEED
        k = f['done'] / (f['done'] + left - FLY_SPEED)
        z1 = self.ground(lv)
        f['z'] = min(1300.0, f['z0'] + (z1 - f['z0']) * k + (f['arc'] + abs(z1 - f['z0']) * 0.3) * math.sin(math.pi * k))   # ponytail: ceiling height in cells is the bedroom's
        self.fly = (int(f['x']), int(f['y']))
        return False

    def jump(self):
        self.shadow = None
        self.escaped = 6
        if self.surfaces and not self.flight and self.take_off():   # in the room the escape jump is a take-off
            return
        fx, fy = self.fly
        spots = [(x, y) for x in range(fx - 12, fx + 13) for y in range(fy - 12, fy + 13)
                 if not self.blocked(x, y) and 6 <= abs(x - fx) + abs(y - fy) <= 12]
        if spots:
            self.trail.clear()
            self.fly = random.choice(spots)
        self.shadow = None
        self.escaped = 6

    # ---- scenes
    def scene(self, name):
        """Scenes are laid out on a 52 x 24 patch; in a bigger world (the bedroom) the patch sits in its middle."""
        big, solid = (self.w, self.h), self.solid
        self.w, self.h, self.solid = min(self.w, 52), min(self.h, 24), []
        try:
            self._scene(name)
        finally:
            ox, oy = (big[0] - self.w) // 2, (big[1] - self.h) // 2
            self.w, self.h = big
            self.solid = solid
            sh = lambda p: (p[0] + ox, p[1] + oy)
            self.fly = sh(self.fly)
            self.trail.clear()
            self.items = {sh(p): v for p, v in self.items.items()}
            self.temps = {sh(p): v for p, v in self.temps.items()}
            self.smells = {sh(p): v for p, v in self.smells.items()}
            self.glass, self.rocks = {sh(p) for p in self.glass}, {sh(p) for p in self.rocks}

    def _scene(self, name):
        self.reset()
        w, h = self.w, self.h
        if name == 'obstacles':
            for x in range(6, w - 6, 8):
                gap = random.randint(2, h - 4)
                for y in range(h):
                    if not gap <= y <= gap + 2:
                        self.rocks.add((x, y))
            self.fly = (2, h // 2)
            self.items[(w - 3, h // 2)] = ['sugar', FOOD_UNITS]
        elif name == 'pain':
            for x in range(12, 20):
                for y in range(h // 2 - 4, h // 2 + 5):
                    self.items[(x, y)] = ['bitter', 99]
            self.fly = (6, h // 2)
            self.heading = 0
        elif name == 'threat':
            self.keep_scaring = True
            self.next_scare = 8
            self.give('sugar')
        elif name == 'maze':
            for x in range(4, w - 4):
                self.glass.add((x, 3))
                self.glass.add((x, h - 4))
            for y in range(3, h - 3):
                self.glass.add((4, y))
                self.glass.add((w - 5, y))
            for y in range(3, h - 6):
                self.glass.add((w // 2, y))
            self.glass.discard((4, h // 2))
            self.items[(w // 2 + 3, h // 2)] = ['sugar', FOOD_UNITS]
            self.fly = (1, h // 2)
            self.heading = 0
        elif name == 'learn':
            for x in range(14, 20):
                for y in range(h // 2 - 3, h // 2 + 4):
                    self.items[(x, y)] = ['bitter', 99]
            for x in (w - 8, w - 7):
                for y in (h // 2 - 1, h // 2):
                    self.items[(x, y)] = ['sugar', FOOD_UNITS]
            self.fly = (5, h // 2)
            self.heading = 0
        elif name == 'frustrate':
            self.give('sugar')
            self.mouth_blocked = True
        elif name == 'feast':
            for _ in range(10):
                p = (random.randrange(w), random.randrange(h))
                if p != self.fly:
                    self.items[p] = [random.choice(['sugar', 'sugar', 'salt', 'bitter', 'water']), FOOD_UNITS]


class Arena(Widget):
    DEFAULT_CSS = 'Arena { height: 1fr; }'

    def __init__(self, world, **kw):
        super().__init__(**kw)
        self.world = world
        self.tool = None
        self.mood = 0.0            # >0 pleasure, <0 pain, for the glow around the fly
        self.frame = 0             # animation tick: wing flutter, proboscis pulse

    def on_mount(self):
        self.set_interval(0.2, self.tick)

    def tick(self):
        self.frame += 1
        self.refresh()

    def origin(self):
        w = self.world
        return max(0, (self.size.width - 2 * w.w) // 2), max(0, (self.size.height - w.h) // 2)

    def on_click(self, e):
        if self.tool:
            ox, oy = self.origin()
            self.world.place((e.x - ox) // 2, e.y - oy, self.tool)
            self.refresh()

    def sprite(self):
        """The fly as three cells in a line along its heading: striped abdomen, body, head with red
        eyes. Returns {cell: (markup, style, background or None)}; the abdomen and head only cover
        free floor (the head sits on the food while it eats)."""
        w = self.world
        fx, fy = w.fly
        dx, dy = DIRS[w.heading]
        mood = ('#7a3d00' if w.eating else '#6a0060' if self.mood > 0.25 else
                '#70001e' if self.mood < -0.25 else '#3a4266' if w.mouth_blocked else '#5a3a14')
        parts = {}

        def put(p, text, bg=None, over=False):
            if 0 <= p[0] < w.w and 0 <= p[1] < w.h and (over or not (p in w.items or p in w.glass or p in w.rocks)):
                parts[p] = (text, '', bg)

        if w.escaped:
            put((fx, fy), f'[bold {PINK}]**[/]', '#2a1a6a', over=True)
            return parts
        flutter = w.shadow is not None and self.frame % 2
        put((fx - dx, fy - dy), '[bold #ffd60a]▚▞[/]', '#5a3a00')                         # abdomen
        put((fx, fy), f'[bold {"#9fdcff" if flutter else "#d08a3a"}]██[/]', mood, over=True)  # body + wings
        if w.eating:
            head, bg, over = f'[bold #ff3b3b]●[/][bold {AMBER}]{"◆" if self.frame % 2 else "◇"}[/]', '#7a3d00', True
        elif w.mouth_blocked:
            head, bg, over = '[bold #ff3b3b]●[/][bold #ffffff]■[/]', None, False
        else:
            head, bg, over = '[bold #ff3b3b]●●[/]', None, False                            # big red eyes
        put((fx + dx, fy + dy), head, bg, over)
        return parts

    def clouds(self):
        """Faint smell clouds around food (fruity, green) and poison (musty, olive)."""
        w = self.world
        out = {}
        for odor, colour in (('musty', ('#26260c', '#1d1d0e')), ('fruity', ('#0d2e1c', '#0f2417'))):
            src = np.array([p for p, (kind, _) in w.items.items() if ODOR_OF.get(kind) == odor], float)
            if not len(src):
                continue
            ys, xs = np.mgrid[0:w.h, 0:w.w]
            d = np.sqrt((xs[..., None] - src[:, 0]) ** 2 + (ys[..., None] - src[:, 1]) ** 2).min(-1)
            for y, x in zip(*np.nonzero((d > 0) & (d <= SMELL_RANGE * 1.6))):
                out.setdefault((int(x), int(y)), colour[0] if d[y, x] <= SMELL_RANGE * 0.8 else colour[1])
        return out

    def render(self):
        w = self.world
        ox, oy = self.origin()
        loom = w.loom()
        trail = {p: i for i, p in enumerate(w.trail)}
        fx, fy = w.fly
        sprite = self.sprite()
        clouds = self.clouds()
        out = Text(no_wrap=True, overflow='crop')
        out.append('\n' * oy)
        for y in range(w.h):
            out.append(' ' * ox)
            for x in range(w.w):
                bg = '#101a3a' if (x + y) % 2 else '#0c1430'
                if (x, y) in clouds:
                    bg = clouds[(x, y)]
                if w.shadow is not None:
                    d = ((x - fx) ** 2 + ((y - fy) * 2) ** 2) ** 0.5
                    r = 2 + 14 * loom
                    if d <= r:
                        bg = '#3f24a0' if d < r * 0.5 else '#2a1a6a'
                p = (x, y)
                if p in sprite:
                    text, style, own_bg = sprite[p]
                    out.append_text(Text.from_markup(text, style=f'{style} on {own_bg or bg}'.strip()))
                elif p in w.rocks:
                    out.append('██', '#8a93c8 on #2a3060')
                elif p in w.glass:
                    out.append('▒▒', f'{CYAN} on #003a4a')
                elif p in w.items:
                    kind, amount = w.items[p][:2]
                    icon, floor = FOOD[kind][1], FOOD[kind][2]
                    out.append(icon if amount > FOOD_UNITS // 4 else '░░', f'{FOOD_COLOUR[kind]} on {floor}')
                elif p in trail:
                    out.append('• ', f'bold {RAINBOW[trail[p] % len(RAINBOW)]} on {bg}')
                else:
                    out.append('  ', f'on {bg}')
            out.append('\n')
        return out


def spark(values, top):
    bars = ' ▁▂▃▄▅▆▇█'
    top = max(top, 1e-9)
    return ''.join(bars[min(8, int(v / top * 8 + 0.5))] for v in values)


def gauge(frac, colour, width=18):
    n = int(round(min(1.0, max(0.0, frac)) * width))
    return f'[{colour}]' + '▰' * n + f'[/][#2a3366]' + '▱' * (width - n) + '[/]'


ACTIONS = [  # (id, label, css class)
    ('sugar', 'Give it sugar', 'food'), ('salt', 'Give it salt', 'food'),
    ('water', 'Give it water', 'food'), ('bitter', 'Give it bitter poison', 'danger'),
    ('scare', 'Scare it once', 'danger'), ('keep', 'Keep scaring it', 'danger'),
    ('mouth', 'Cover its mouth', 'ctl'), ('glass', 'Glass in front of food', 'ctl'),
    ('take', 'Take the food away', 'ctl'), ('forget', 'Forget everything it learned', 'ctl'),
]
TITLE = '[b #ff3b3b]F[/][b #ff8c1a]L[/][b #ffd60a]Y[/] [b #00e5ff]B[/][b #3d8bff]R[/][b #9b5cff]A[/][b #ff3df2]I[/][b #ff3b3b]N[/] [b #ffd60a]L[/][b #2ee86b]A[/][b #00e5ff]B[/]'
SCENES = [
    ('roam', 'Free roam'), ('obstacles', 'Obstacle course'), ('pain', 'Pain zone'),
    ('threat', 'Constant threat'), ('maze', 'Glass maze'), ('feast', 'Mixed buffet'),
    ('frustrate', 'Frustration test'), ('learn', 'Learning test'),
]
SCENE_NOTE = {
    'roam': 'An empty floor. Watch it walk. Draw rocks or food in its way.',
    'obstacles': 'Rock walls with gaps, sugar at the far end. Every bump fires its touch neurons and it backs off.',
    'pain': 'A floor of bitter poison ahead. When its pain circuits light up, it turns away.',
    'threat': 'It has sugar, but a shadow keeps coming back. Food or fear?',
    'maze': 'Sugar inside a glass box with one way in. It can bump around for a long time.',
    'feast': 'Sugar, salt, water and poison scattered around.',
    'frustrate': 'Sugar right beside it, but its mouth is covered. Watch frustration build until it gives up.',
    'learn': 'Poison that smells musty, then fruity-smelling sugar. The first time it walks into the poison. '
             'Run the scene again: its mushroom body remembers, and it turns away from the musty smell.',
}
TOOLS = [('rock', 'rock'), ('glass', 'glass'), ('sugar', 'sugar'), ('bitter', 'poison'), ('erase', 'erase')]


class LabScreen(Screen):
    BINDINGS = [
        Binding('up', 'move(0,-1)', 'Move fly', priority=True), Binding('down', 'move(0,1)', show=False, priority=True),
        Binding('left', 'move(-1,0)', show=False, priority=True), Binding('right', 'move(1,0)', show=False, priority=True),
        Binding('w', 'walk', 'Walk on/off'), Binding('f', 'speed', 'Speed'), Binding('space', 'pause', 'Pause'), Binding('ctrl+q', 'app.quit', 'Quit'),
    ]
    SENSES = [('sugar', ['LB3c'], AMBER), ('bitter', BITTER, RED), ('salt', ['LB3d'], YELLOW),
              ('water', ['LB3a'], BLUE), ('touch', TOUCH, CYAN), ('shadow', ['LPLC2'], VOID),
              ('fruity', FRUITY, GREEN), ('musty', MUSTY, '#c8b84a')]

    def __init__(self, brain, map_xy):
        super().__init__()
        self.brain, self.map_xy = brain, map_xy
        self.world = World()
        self.val = valence.load()
        self.hist = {k: deque([0.0] * HIST, maxlen=HIST) for k in
                     [s[0] for s in self.SENSES] + ['pleasure', 'pain', 'frustration', 'eat', 'run']}
        self.joy = self.hurt = 0.0
        self.values = {}
        self.teach = (0.0, 0.0)
        self.forget_now = False
        self.t = 0.0
        self.slow = 1.0
        self.paused = False
        self.stop = threading.Event()
        self.flash = ''
        self.scene_note = SCENE_NOTE['roam']

    def compose(self) -> ComposeResult:
        with Horizontal(id='top'):
            yield Static(TITLE + f'  [{DIM}]a real fruit fly brain · 138,639 neurons wired as in a real fly[/]', id='brand')
            yield Static('', id='clock')
            yield Button('Pause', id='pause')
        with Horizontal(id='main'):
            with VerticalScroll(id='left'):
                yield Static('DO SOMETHING', classes='eyebrow')
                for key, label, cls in ACTIONS:
                    yield Button(label, id=f'a_{key}', classes=f'act {cls}')
                yield Static('SCENES', classes='eyebrow')
                for key, label in SCENES:
                    yield Button(label, id=f's_{key}', classes='act scene')
                yield Static('DRAW  (pick, then click the floor)', classes='eyebrow')
                with Horizontal(classes='tools'):
                    for key, label in TOOLS[:3]:
                        yield Button(label, id=f't_{key}', classes='tool')
                with Horizontal(classes='tools'):
                    for key, label in TOOLS[3:]:
                        yield Button(label, id=f't_{key}', classes='tool')
                yield Button('Walks on its own: ON  (w)', id='walk', classes='act ctl')
                yield Button('Speed: normal  (f)', id='speed', classes='act ctl')
            with Vertical(id='center'):
                yield Arena(self.world, id='arena')
                with Horizontal(id='decide'):
                    yield Static('', id='eat', classes='box')
                    yield Static('', id='run', classes='box')
                    yield Static('', id='joy', classes='box')
                    yield Static('', id='hurt', classes='box')
                    yield Static('', id='frus', classes='box')
                yield Static('', id='why')
            with Vertical(id='right'):
                yield Static('', id='signals')
                yield Static('', id='memory')
                yield Static(f'[{PINK}]■[/] pleasure  [{RED}]■[/] pain  [{AMBER}]■[/] senses  [{GREEN}]■[/] memory  [{YELLOW}]■[/] decisions\n[#ff3b3b]■[/][#ffd60a]■[/][#2ee86b]■[/][#00e5ff]■[/][#3d8bff]■[/] other neurons, coloured by brain area', id='legend')
                yield BrainMap(id='map')
        yield Footer()

    def on_mount(self):
        b, v = self.brain, self.val
        self.colour = np.full(b.n, 5, np.uint8)
        self.colour[v['pleasure']] = 10
        self.colour[np.concatenate([v['pain_bitter'], v['pain_threat']])] = 11
        self.colour[np.concatenate([b.groups[t] for t in SENSOR_TYPES])] = 6
        self.colour[np.concatenate([ix for t, ix in b.groups.items() if t.startswith(('KC', 'MBON'))])] = 13
        self.colour[np.concatenate([b.groups['MN9'], b.groups['DNp01']])] = 12
        self.query_one(BrainMap).setup(*self.map_xy)
        self.query_one('#eat').border_title = 'EAT?'
        self.query_one('#run').border_title = 'RUN?'
        self.query_one('#joy').border_title = 'PLEASURE'
        self.query_one('#hurt').border_title = 'PAIN'
        self.query_one('#joy').border_subtitle = 'good-only circuits'
        self.query_one('#hurt').border_subtitle = 'bad-only circuits'
        self.query_one('#frus').border_title = 'FRUSTRATION'
        self.query_one('#frus').border_subtitle = 'added layer'
        self.paint_boxes(0, 0)
        self.query_one('#why', Static).update(f'[{DIM}]{self.scene_note}[/]')
        self.speed = 1
        self.walker = self.set_interval(SPEEDS[self.speed][1], self.walk_step)
        self.run_brain()

    def walk_step(self):
        if not self.paused and self.world.step():
            self.query_one(Arena).refresh()

    def action_speed(self):
        self.speed = (self.speed + 1) % len(SPEEDS)
        self.walker.stop()
        self.walker = self.set_interval(SPEEDS[self.speed][1], self.walk_step)
        self.query_one('#speed', Button).label = f'Speed: {SPEEDS[self.speed][0]}  (f)'

    # ---- live loop: what it senses -> 50 ms of brain -> what it does
    @work(thread=True, exclusive=True, group='lab')
    def run_brain(self):
        b = self.brain
        b.live_start(SENSOR_TYPES)
        try:
            while not self.stop.is_set():
                if self.paused:
                    self.stop.wait(0.1)
                    continue
                if self.forget_now:
                    b.forget()
                    self.forget_now = False
                t0 = time.perf_counter()
                teach = self.world.teaching()
                rates, values = b.live_step(self.world.senses(), CHUNK_MS, *teach)
                spent = time.perf_counter() - t0
                self.app.call_from_thread(self.after_chunk, rates, spent, values, teach)
                if spent < CHUNK_MS / 1000:              # faster than real time: wait, so brain time = real time
                    self.stop.wait(CHUNK_MS / 1000 - spent)
        finally:
            b.live_stop()

    def after_chunk(self, rates, spent=CHUNK_MS / 1000, values=None, teach=(0.0, 0.0)):
        b, w, v = self.brain, self.world, self.val
        self.t += CHUNK_MS / 1000
        for name, types, _ in self.SENSES:
            self.hist[name].append(max(b.type_rate(rates, t) for t in types))
        eat, run = b.type_rate(rates, 'MN9'), b.type_rate(rates, 'DNp01')
        level = lambda k: rates[v[k]].mean() / float(v[k + '_ref'])
        self.joy += 0.35 * (min(1.0, level('pleasure')) - self.joy)
        self.hurt += 0.35 * (min(1.0, max(level('pain_bitter'), level('pain_threat'))) - self.hurt)
        for k, x in (('eat', eat), ('run', run), ('pleasure', 100 * self.joy), ('pain', 100 * self.hurt)):
            self.hist[k].append(x)
        self.values, self.teach = values or {}, teach
        events = w.react(eat, run, self.hist['touch'][-1], self.hurt, self.values)
        self.hist['frustration'].append(100 * w.frustration)
        if 'gave_up' in events:
            self.flash = f'[b {YELLOW}]Too frustrated: it gave up on the food and walked away.[/]'
        arena = self.query_one(Arena)
        arena.mood = self.joy - self.hurt
        idx = np.flatnonzero(rates > 0)
        self.query_one(BrainMap).show(idx, np.maximum(rates[idx], 30), self.colour[idx])
        if 'escape' in events:
            self.flash = f'[b {VOID}]It ran! Its escape neuron fired at {run:.0f} Hz and it jumped clear of the shadow.[/]'
        self.paint_boxes(eat, run)
        self.query_one('#why', Static).update(self.explain(eat, run))
        self.draw_signals(int((rates > 0).sum()))
        self.draw_memory()
        self.slow += 0.2 * (max(1.0, spent / (CHUNK_MS / 1000)) - self.slow)
        pace = '[#2ee86b]real time[/]' if self.slow < 1.15 else f'[{AMBER}]{self.slow:.1f}x slow motion[/]'
        self.query_one('#clock', Static).update(f'[{DIM}]brain time[/] [b]{self.t:5.2f} s[/]  {pace}')
        arena.refresh()

    def paint_boxes(self, eat, run):
        def box(sel, on, big, frac, colour, sub):
            node = self.query_one(sel, Static)
            node.set_class(on, 'on')
            node.update(f'[b {colour if on else DIM}]{big}[/]  [{DIM}]{sub}[/]\n{gauge(frac, colour)}')
        box('#eat', eat >= FEED_HZ, 'YES' if eat >= FEED_HZ else 'no', eat / 150, AMBER, f'{eat:.0f} Hz')
        box('#run', run >= ESCAPE_HZ, 'YES' if run >= ESCAPE_HZ else 'no', run / 200, BLOOD, f'{run:.0f} Hz')
        box('#joy', self.joy >= 0.2, f'{100 * self.joy:3.0f}%', self.joy, PINK, '')
        box('#hurt', self.hurt >= 0.2, f'{100 * self.hurt:3.0f}%', self.hurt, RED, '')
        f = self.world.frustration
        box('#frus', f >= 0.2, f'{100 * f:3.0f}%', f, YELLOW, '')

    def explain(self, eat, run):
        w = self.world
        tastes = w.contact()
        lines = [f'[b]It is {w.doing}.[/]']
        if w.shadow is not None:
            lines.append('A shadow is coming at it: its looming detectors fire and drive the escape neuron.')
        if tastes:
            lines.append(f'Its feet touch [b]{" and ".join(tastes)}[/].')
        if eat >= FEED_HZ and w.mouth_blocked and not w.gave_up:
            lines.append(f'[{AMBER}]Its brain keeps saying EAT ({eat:.0f} Hz) but its mouth is covered.[/] '
                         f'[{YELLOW}]Frustration is building ({100 * w.frustration:.0f}%).[/]')
        elif w.gave_up:
            lines.append(f'[{YELLOW}]It has given up on food for now and walks away, restless.[/]')
        elif w.frustration >= 0.3:
            lines.append(f'[{YELLOW}]It is frustrated ({100 * w.frustration:.0f}%): restless, and tastes matter less to it.[/]')
        if 'bitter' in tastes and ('sugar' in tastes or 'salt' in tastes) and eat < FEED_HZ:
            lines.append(f'[{RED}]The bitter taste cancels the urge to eat.[/]')
        if w.shadow is not None and ('sugar' in tastes or 'salt' in tastes) and eat < FEED_HZ:
            lines.append(f'[{BLOOD}]Fear beats food: the threat shuts down the urge to eat.[/]')
        if self.joy >= 0.2:
            lines.append(f'[{PINK}]Its pleasure circuits are lit ({100 * self.joy:.0f}%).[/]')
        if self.hurt >= 0.2:
            lines.append(f'[{RED}]Its pain circuits are lit ({100 * self.hurt:.0f}%).[/]')
        if tastes == ['water']:
            lines.append(f'[{DIM}]Water reaches its taste neurons but nothing downstream responds: this model has no thirst.[/]')
        if w.doing.startswith('avoiding the'):
            lines.append(f'[b {GREEN}]It remembers: it learned that smell means pain, so it turns away before touching anything.[/]')
        elif w.doing.startswith('following the'):
            lines.append(f'[b {GREEN}]It remembers: it learned that smell means food, so it heads toward it.[/]')
        reward, punish = self.teach
        if punish:
            lines.append(f'[{RED}]Punishment dopamine fires: it is learning that the smell around it means pain.[/]')
        elif reward and w.odor_levels():
            lines.append(f'[{GREEN}]Reward dopamine fires: it is learning that the smell around it means food.[/]')
        if self.flash:
            lines.append(self.flash)
            if not w.escaped:
                self.flash = ''
        if len(lines) == 1:
            lines.append(f'[{DIM}]{self.scene_note}[/]')
        return '  '.join(lines)

    def draw_memory(self):
        rows = [f'[b {GREEN}]WHAT IT HAS LEARNED[/]  [{DIM}](mushroom body memory)[/]']
        for odor in ('fruity', 'musty'):           # the terminal lab has no vinegar drops or male to learn from
            v = self.values.get(odor, 0.0)
            n = int(round(abs(v) * 10))
            bar = (' ' * (10 - n) + f'[{RED}]' + '█' * n + '[/]' + '│' + ' ' * 10) if v < 0 else \
                  (' ' * 10 + '│' + f'[{GREEN}]' + '█' * n + '[/]' + ' ' * (10 - n))
            word = '= pain' if v <= -LEARNED_TURN else '= food' if v >= LEARNED_TURN else 'unknown'
            rows.append(f'  {odor:7s}{bar} {100 * v:+4.0f}% [{DIM}]{word}[/]')
        reward, punish = self.teach
        rows.append(f'  [{DIM}]teaching now:[/] ' + (f'[b {GREEN}]reward dopamine (PAM)[/]' if reward else
                                                      f'[b {RED}]punishment dopamine (PPL1)[/]' if punish else f'[{DIM}]none[/]'))
        self.query_one('#memory', Static).update('\n'.join(rows))

    def draw_signals(self, firing):
        rows = [f'[b #00e5ff]WHAT IT SENSES[/]']
        for name, _, colour in self.SENSES:
            h = self.hist[name]
            rows.append(f'  {name:9s}[{colour}]{spark(h, 200)}[/] {h[-1]:4.0f} Hz')
        rows.append(f'[b {PINK}]HOW IT FEELS[/]')
        for name, colour in (('pleasure', PINK), ('pain', RED), ('frustration', YELLOW)):
            h = self.hist[name]
            rows.append(f'  {name:9s}[{colour}]{spark(h, 100)}[/] {h[-1]:4.0f} %')
        rows.append(f'[b {YELLOW}]WHAT IT DECIDES[/]')
        for name, label, colour in (('eat', 'EAT', AMBER), ('run', 'RUN', BLOOD)):
            h = self.hist[name]
            rows.append(f'  {label:9s}[{colour}]{spark(h, 200)}[/] {h[-1]:4.0f} Hz')
        rows.append(f'[{DIM}]  {firing:,} of {self.brain.n:,} neurons firing[/]')
        self.query_one('#signals', Static).update('\n'.join(rows))

    # ---- buttons and keys
    @on(Button.Pressed)
    def pressed(self, e: Button.Pressed):
        bid = e.button.id or ''
        w, arena = self.world, self.query_one(Arena)
        kind, _, key = bid.partition('_')
        if bid == 'pause':
            return self.action_pause()
        if bid == 'walk':
            return self.action_walk()
        if bid == 'speed':
            return self.action_speed()
        if kind == 'a':
            if key in FOOD:
                if not w.give(key):
                    self.notify('No room around it. Take the food away first.', severity='warning')
            elif key == 'scare':
                w.scare()
            elif key == 'keep':
                w.keep_scaring = not w.keep_scaring
                w.next_scare = 0
                e.button.label = 'Stop scaring it' if w.keep_scaring else 'Keep scaring it'
            elif key == 'mouth':
                w.mouth_blocked = not w.mouth_blocked
                e.button.label = 'Uncover its mouth' if w.mouth_blocked else 'Cover its mouth'
            elif key == 'glass':
                w.glass_in_front()
                self.sync_walk()
            elif key == 'take':
                w.take_food()
            elif key == 'forget':
                self.forget_now = True
                self.notify('Its mushroom body memories are wiped.', timeout=2)
        elif kind == 's':
            w.scene(key)
            self.scene_note = SCENE_NOTE[key]
            self.query_one('#a_mouth', Button).label = 'Cover its mouth'
            self.query_one('#a_keep', Button).label = 'Stop scaring it' if w.keep_scaring else 'Keep scaring it'
            self.sync_walk()
        elif kind == 't':
            arena.tool = None if arena.tool == key else key
            for b in self.query('.tool'):
                b.set_class(b.id == f't_{arena.tool}', 'picked')
            if arena.tool:
                self.notify(f'Click the floor to place {key}. Click {key} again to stop.', timeout=2)
        self.flash = ''
        arena.refresh()

    def sync_walk(self):
        self.query_one('#walk', Button).label = f'Walks on its own: {"ON" if self.world.walking else "OFF"}  (w)'

    def action_walk(self):
        self.world.walking = not self.world.walking
        self.sync_walk()

    def action_move(self, dx, dy):
        self.world.move(dx, dy)
        self.query_one(Arena).refresh()

    def action_pause(self):
        self.paused = not self.paused
        self.query_one('#pause', Button).label = 'Resume' if self.paused else 'Pause'


def check():
    random.seed(1)
    w = World()
    w.hunger = 1.0                                                   # starving: full sugar response
    assert w.give('sugar') and w.contact() == ['sugar'] and w.senses()['LB3c'] == STIM_HZ
    w.hunger = 0.0                                                   # full: sugar barely registers
    assert w.senses()['LB3c'] < 0.4 * STIM_HZ
    w.hunger = HUNGER_START
    w.react(eat_hz=80, run_hz=0)
    assert w.eating and w.eaten == 1 and w.doing == 'eating', 'EAT + food touching = a bite, and it stays put'
    w.mouth_blocked = True
    start = w.fly
    w.react(eat_hz=80, run_hz=0)
    assert not w.eating and w.fly == start, 'covered mouth: wants to eat, does not walk off'
    w.reset()
    for p in w.around():
        w.place(*p, 'rock')
    w.step()
    assert w.doing == 'bumped into something' and 'BM_Ant' in w.senses() and not w.step(), 'a rock stops it, it feels the bump and waits for its brain'
    before = w.heading
    w.react(0, 0, touch_hz=150)
    assert w.doing == 'backing off an obstacle' and w.heading != before, 'touch neurons firing -> back off and turn'
    w.reset()
    fx, fy = w.fly
    w.place(fx + 1, fy, 'bitter')
    assert set(BITTER) <= set(w.senses())
    w.react(0, 0, pain=0.8)
    assert w.doing == 'turning away from pain' and abs(w.fly[0] + 1 - (fx + 1)) + abs(w.fly[1] - fy) > 1, 'pain -> moves away from the bitter'
    w.reset()
    w.scare()
    start = w.fly
    assert 'escape' in w.react(0, run_hz=150) and w.fly != start and w.shadow is None, 'RUN = jump'
    w.reset()
    w.keep_scaring = True
    scares = 0
    for _ in range(200):
        had = w.shadow is not None
        w.react(0, 0)
        scares += (w.shadow == 0)
    assert scares >= 3, 'keep scaring: the shadow keeps coming back'
    w.reset()
    moved = sum(w.step() and w.doing == 'walking' for _ in range(5))
    assert moved >= 3 and len(w.trail) >= 3, 'it walks on its own and leaves a trail'
    w.reset()
    w.fly, w.heading = (5, 5), 0
    w.items[(7, 5)] = ['sugar', FOOD_UNITS]
    w.step()
    assert not w.free_to_walk and 'sugar' in w.contact(), 'it stops when its feet reach food'
    w.react(eat_hz=80, run_hz=0)
    assert w.eating, 'then its brain decides to eat'
    for name in SCENE_NOTE:
        w.scene(name)
        assert not w.blocked(*w.fly), f'scene {name}: fly starts on open floor'
    w.reset()
    w.scene('frustrate')
    taste_before = w.senses()['LB3c']
    for _ in range(200):
        ev = w.react(eat_hz=80, run_hz=0)
        if 'gave_up' in ev:
            break
    assert 'gave_up' in ev and w.frustration >= GIVE_UP_AT, 'blocked from eating -> frustration builds until it gives up'
    w.gave_up = 0
    assert w.senses().get('LB3c', 0) < taste_before, 'a frustrated fly pays less attention to the taste'
    w.give_up()
    assert w.step() and w.gave_up, 'after giving up it walks away'
    peak = w.frustration
    for _ in range(300):
        w.react(eat_hz=0, run_hz=0)
    assert w.frustration < peak / 3, 'frustration cools down when nothing frustrates it'
    w.reset()
    fx, fy = w.fly
    w.place(fx + 4, fy, 'bitter')
    assert 'musty' in w.odor_levels() and w.senses().get('ORN_DL5', 0) > 0, 'poison gives off the musty smell'
    w.heading = 0
    ev = w.react(0, 0, values={'musty': -0.5})
    assert 'avoid_smell' in ev and DIRS[w.heading][0] < 0, 'a smell learned as bad: it turns away'
    w.reset()
    w.place(fx + 4, fy, 'sugar')
    w.heading = 4
    ev = w.react(0, 0, values={'fruity': 0.6})
    assert 'seek_smell' in ev and DIRS[w.heading][0] > 0, 'a smell learned as good: it heads toward it'
    w.reset()
    ev = w.react(0, 0, values={'fruity': 0.0})
    assert 'seek_smell' not in ev, 'no memory: no steering'
    w.place(fx + 3, fy, 'vinegar')
    assert 'vinegar' in w.odor_levels() and w.senses().get('ORN_DC4', 0) > 0, 'a vinegar drop smells of vinegar'
    w.heading = 4
    ev = w.react(0, 0, values={'vinegar': 0.6})
    assert 'seek_smell' in ev and DIRS[w.heading][0] > 0, 'vinegar learned as good: it heads toward the drop'
    w.reset()
    w.male = {'pos': (fx - 3, fy), 'heading': 0}
    w.heading = 4
    ev = w.react(0, 0, values={'cva': -0.5})
    assert 'avoid_smell' in ev and DIRS[w.heading][0] > 0 and 'cVA' in w.doing, 'cVA learned as bad: it steers off the male'
    w.reset()
    w.give('bitter')
    assert w.teaching() == (0.0, 1.0), 'tasting bitter = punishment signal'
    w.reset()
    w.give('sugar')
    assert w.teaching() == (1.0, 0.0), 'tasting sugar = reward signal'
    w.scene('learn')
    assert not w.blocked(*w.fly)
    print('lab world OK')


if __name__ == '__main__':
    check()
