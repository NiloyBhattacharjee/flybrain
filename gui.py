"""Browser UI for Possession.  python gui.py  ->  opens http://127.0.0.1:8765

Serves gui/index.html and a small JSON API over the real brain. Game rules live in possession.py.
"""
import json
import sys
import threading
import webbrowser
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import numpy as np
import pandas as pd

import possession as G
from brain import Brain, ANN

PORT = 8765
PAGE = Path(__file__).parent / 'gui' / 'index.html'
lock = threading.Lock()          # one brain, one probe at a time
brain = None
INIT = None


def positions():
    """Front view of every neuron (x right, y down), scaled so the long side is 1000."""
    a = (pd.read_csv(ANN, sep='\t', usecols=['root_id', 'pos_x', 'pos_y'], dtype={'root_id': 'int64'})
         .drop_duplicates('root_id').set_index('root_id').reindex(brain.ids))
    x, y = a.pos_x.fillna(a.pos_x.median()).to_numpy(), a.pos_y.fillna(a.pos_y.median()).to_numpy()
    span = max(x.max() - x.min(), y.max() - y.min())
    px, py = np.round((x - x.min()) / span * 1000), np.round((y - y.min()) / span * 1000)
    return np.stack([px, py], 1).astype(int).ravel().tolist(), float((x.max() - x.min()) / (y.max() - y.min()))


def level_info(lv):
    return dict(name=lv['name'], story=lv['story'], goal=G.goal_text(lv), kind=lv['goal'][0], op=lv['goal'][1],
                threshold=lv['goal'][2], will=lv['will'], max_wake=lv['max_wake'], max_bind=lv['max_bind'],
                whispers=lv['whispers'], par=lv['par'], hints=lv['hints'])


def idx_of(types):
    return sorted({int(i) for t in types for i in brain.groups.get(t, [])})


def api_whisper(body):
    lv = G.LEVELS[int(body['level'])]
    wake = [brain.find(t) for t in body.get('wake', [])]
    bind = [brain.find(t) for t in body.get('bind', [])]
    if None in wake + bind:
        return 400, {'error': 'Unknown neuron type.'}
    err = G.legal(brain, lv, wake, bind)
    if err:
        return 400, {'error': err}
    with lock:
        v, rates = G.whisper(brain, lv, wake, bind)
    firing = np.flatnonzero(rates > 0)
    kind = lv['goal'][0]
    return 200, dict(
        value=float(v), met=bool(G.met(lv, v)), firing=int(len(firing)), seizure=bool(len(firing) >= G.SEIZURE),
        responders=[dict(type=t, role=r, hz=float(h), frac=f) for t, r, h, f in brain.responders(rates, 12)],
        active=dict(idx=firing.tolist(), hz=rates[firing].round(1).tolist()),
        marks=dict(target=idx_of([kind]) if kind != 'firing' else [], wake=idx_of(wake + lv['will']), bind=idx_of(bind)),
    )


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, obj=None, body=None, ctype='application/json'):
        data = body if body is not None else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path == '/':
            return self.send(200, body=PAGE.read_bytes(), ctype='text/html; charset=utf-8')
        if u.path == '/api/init':
            return self.send(200, INIT)
        if u.path == '/api/catalog':
            rows = brain.catalog(q.get('q', ''))[:60]
            return self.send(200, [dict(type=t, role=r, n=k) for t, r, k in rows])
        if u.path == '/api/trace':
            t = brain.find(q.get('t', ''))
            if not t:
                return self.send(404, {'error': 'Unknown neuron type.'})
            down, up = brain.trace(t, 10)
            fmt = lambda rows: [dict(type=x, role=r, syn=s, sign=g) for x, r, s, g in rows]
            return self.send(200, dict(type=t, role=brain.role.get(t, ''), n=len(brain.groups[t]),
                                       down=fmt(down), up=fmt(up), idx=idx_of([t])))
        self.send(404, {'error': 'not found'})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
        path = urlparse(self.path).path
        if path == '/api/check':
            lv = G.LEVELS[int(body['level'])]
            names = [brain.find(t) for t in body.get('wake', []) + body.get('bind', [])]
            if None in names:
                return self.send(200, {'error': 'No neuron type by that name.'})
            n_w = len(body.get('wake', []))
            return self.send(200, {'error': G.legal(brain, lv, names[:n_w], names[n_w:]),
                                   'canonical': names})
        if path == '/api/whisper':
            code, obj = api_whisper(body)
            return self.send(code, obj)
        self.send(404, {'error': 'not found'})


def main():
    global brain, INIT
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    print('Something stirs. Loading 138,639 neurons and 15 million synapses...', flush=True)
    brain = Brain()
    pos, aspect = positions()
    INIT = dict(n=brain.n, pos=pos, aspect=aspect, levels=[level_info(lv) for lv in G.LEVELS])
    srv = ThreadingHTTPServer(('127.0.0.1', PORT), Handler)
    url = f'http://127.0.0.1:{PORT}/'
    print(f'Ready: {url}  (Ctrl+C to stop)', flush=True)
    if '--no-browser' not in sys.argv:
        webbrowser.open(url)
    srv.serve_forever()


if __name__ == '__main__':
    main()
