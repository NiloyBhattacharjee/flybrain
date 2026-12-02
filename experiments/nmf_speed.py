"""NeuroMechFly feasibility: walk the physics fly for 1 s with flygym's turning controller, headless.

    .venv-nmf\Scripts\python experiments\nmf_speed.py
"""
import time

import numpy as np
from flygym import Fly
from flygym.examples.locomotion import HybridTurningController

sensors = [f'{leg}{seg}' for leg in ['LF', 'LM', 'LH', 'RF', 'RM', 'RH'] for seg in ['Tibia', 'Tarsus1', 'Tarsus2', 'Tarsus3', 'Tarsus4', 'Tarsus5']]
fly = Fly(contact_sensor_placements=sensors, enable_adhesion=True, draw_adhesion=False)
sim = HybridTurningController(fly=fly, cameras=[], timestep=1e-4)
obs, _ = sim.reset(seed=0)
steps = int(1.0 / sim.timestep)
t0 = time.perf_counter()
for k in range(steps):
    drive = np.array([1.0, 0.6]) if k > steps // 2 else np.array([1.0, 1.0])   # straight, then a right turn
    obs, *_ = sim.step(drive)
wall = time.perf_counter() - t0
pos, heading = obs['fly'][0], obs['fly_orientation']
print(f'1 s of fly time took {wall:.1f} s ({wall:.1f}x slower than real time)')
print('moved to', np.round(pos[:2], 2), 'mm; heading vector', np.round(heading[:2], 2))
assert np.linalg.norm(pos[:2]) > 3, 'the physics fly should have walked a few mm'
