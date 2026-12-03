"""Brain server for the Godot game. python server.py  (play3d.py starts it for you)

Listens on 127.0.0.1:47800. Protocol: one JSON object per line, both ways.
  server -> game: {"type": "init", ...} once (arena size, 3D neuron positions and colours), then a
                  {"type": "state", ...} every 50 ms of brain time (see sim.Sim.step)
  game -> server: {"cmd": "action"|"scene"|"place"|"move", ...} (see sim.Sim.command), and
                  {"cmd": "eyes", "w", "h", "l", "r"} ~20 times a second: what each eye sees, base64 8-bit grey
"""
import json
import os
import select
import socket
import sys
import time

import numpy as np

import room
from brain import positions3d
from fastbrain import FastBrain
from lab import ODOR_ORNS, CHUNK_MS
from sim import Sim, STIM, DRUGS, LESIONS

HOST = '127.0.0.1'
PORT = int(os.environ.get('FLYBRAIN_PORT', 47800))


def send(conn, obj):
    conn.sendall((json.dumps(obj, separators=(',', ':')) + '\n').encode())


def serve(conn, sim, init):
    send(conn, init)
    buf = b''
    while True:
        t0 = time.perf_counter()
        while select.select([conn], [], [], 0)[0]:                # take every command waiting
            data = conn.recv(65536)
            if not data:
                return
            buf += data
            *lines, buf = buf.split(b'\n')
            for line in lines:
                if line.strip():
                    reply = sim.command(json.loads(line))
                    if reply:
                        send(conn, reply)
        if sim.paused:
            time.sleep(0.05)
            continue
        send(conn, sim.step())
        spare = CHUNK_MS / 1000 - (time.perf_counter() - t0)    # keep brain time = real time when we can
        if spare > 0:
            time.sleep(spare)


def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    print('Waking the brain...', flush=True)
    brain = FastBrain(fix_smell=True)
    brain.probe(wake=['LB3c'], ms_run=5)                         # compile the kernel
    brain.enable_learning(ODOR_ORNS, rate=0.15)
    eyes = None
    if os.environ.get('FLYBRAIN_EYES', '1') != '0':
        try:
            from vision import Eyes
            print('Opening its eyes (optic lobe model)...', flush=True)
            eyes = Eyes(brain)
        except ImportError as e:                                      # flyvis not installed: the game still runs, blind
            print('No eyes (pip install flyvis to add them):', e, flush=True)
    sim = Sim(brain, eyes)
    pos = positions3d(brain.ids)
    init = {'type': 'init', 'w': sim.world.w, 'h': sim.world.h, 'cell_m': room.CELL_M, 'surfaces': [[x['name'], x['z'], *x['rect']] for x in sim.world.surfaces], 'n': brain.n,
            'pos': np.round(pos, 3).ravel().tolist(), 'cat': sim.cat.tolist(),
            'region': sim.region.tolist(), 'stim': [[k, l, kind] for k, l, _, kind in STIM],
            'drugs': [[k, l, what] for k, l, *_, what in DRUGS], 'lesions': [list(x) for x in LESIONS]}
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, PORT))
    srv.listen(1)
    print(f'READY on {HOST}:{PORT}', flush=True)
    while True:
        conn, _ = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print('game connected', flush=True)
        try:
            serve(conn, sim, init)
        except (ConnectionError, OSError) as e:
            print('game disconnected:', e, flush=True)
        finally:
            conn.close()


if __name__ == '__main__':
    main()
