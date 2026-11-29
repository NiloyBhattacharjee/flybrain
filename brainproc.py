"""Run the brain in its own process so the screen and the fly never wait on it.

Brian2's simulation holds Python's global lock while it computes, which starves the UI's timers
when both share a process. RemoteBrain has the same live_* methods as Brain; the child runs
fastbrain.FastBrain (the same model, checked against Brian2 by `python fastbrain.py`).
"""
import multiprocessing as mp

import numpy as np

from brain import Atlas


def _serve(conn, odors):
    from fastbrain import FastBrain          # same model as brain.Brain, only active neurons simulated
    b = FastBrain(fix_smell=True)            # antennal-lobe sign fix, so smell works (see fastbrain.py)
    b.probe(wake=['LB3c'], ms_run=5)         # compile the kernel before saying ready
    if odors:
        b.enable_learning(odors, rate=0.15)  # mushroom-body learning; measures each odor's Kenyon cells
    conn.send('ready')
    while True:
        cmd, *args = conn.recv()
        if cmd == 'start':
            b.live_start(*args)
            conn.send('ok')
        elif cmd == 'step':
            r = b.live_step(*args)
            idx = np.flatnonzero(r)
            values = b.odor_values() if hasattr(b, 'ls') else {}
            conn.send((idx.astype(np.int32), r[idx].astype(np.float32), values))   # only firing neurons cross over
        elif cmd == 'forget':
            b.forget()
            conn.send('ok')
        elif cmd == 'stop':
            b.live_stop()
            conn.send('ok')
        elif cmd == 'quit':
            return


class RemoteBrain(Atlas):
    def __init__(self, odors=None):
        super().__init__()
        ctx = mp.get_context('spawn')
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_serve, args=(child, odors), daemon=True)
        self.proc.start()

    def wait_ready(self):
        msg = self.conn.recv()
        assert msg == 'ready', msg

    def live_start(self, types):
        self.conn.send(('start', types))
        self.conn.recv()

    def live_step(self, rates, ms_run=50, reward=0.0, punish=0.0):
        """Returns (every neuron's rate this chunk, learned value of each odor)."""
        self.conn.send(('step', rates, ms_run, reward, punish))
        idx, vals, values = self.conn.recv()
        out = np.zeros(self.n)
        out[idx] = vals
        return out, values

    def forget(self):
        self.conn.send(('forget',))
        self.conn.recv()

    def live_stop(self):
        self.conn.send(('stop',))
        self.conn.recv()

    def close(self):
        try:
            self.conn.send(('quit',))
        except OSError:
            pass
        self.proc.join(timeout=2)
        if self.proc.is_alive():
            self.proc.kill()
