"""FLY BRAIN LAB: give a real fruit fly brain things to sense and watch what it decides.

    python fly.py

The brain is the FlyWire v783 connectome as a spiking model (Shiu et al. 2024), via brain.py.
"""
import sys

from textual.app import App, ComposeResult
from textual.containers import Vertical
from textual.screen import Screen
from textual import on, work
from textual.widgets import Button, LoadingIndicator, Static

from brainproc import RemoteBrain            # the brain runs in its own process, so the screen never waits on it
from brainmap import VOID, AMBER, BONE, DIM, BLOOD
from lab import LabScreen, ODOR_ORNS


INTRO = f"""This is a real fruit fly's brain: [b]138,639 neurons[/], each one wired exactly as in a real fly.

It walks around on its own. You give it things, put obstacles in its way, scare it.
It senses them, and its brain decides what to do. Nothing is scripted.

Watch four things:
  [b {AMBER}]EAT?[/]       its feeding neuron. When it fires, it stops and eats.
  [b {BLOOD}]RUN?[/]       its escape neuron. When it fires, it jumps away.
  [b #ff3df2]PLEASURE[/]   circuits that light up only for good things (sugar, salt).
  [b #ff2e63]PAIN[/]       circuits that light up only for bad things (bitter, a threat).
  [b #ffd60a]FRUSTRATION[/] builds when it wants to eat but can't, or keeps bumping into things;
               too much and it gives up. (An added layer: the wiring itself has no frustration.)

[{DIM}]Its walking is a simple built-in pattern (this is a brain model, with no leg circuitry);
the brain decides when it stops, eats, flees, turns away from pain or backs off an obstacle.[/]"""


class Loading(Screen):
    def compose(self) -> ComposeResult:
        with Vertical(id='introbox'):
            yield Static('[b #ff3b3b]F[/] [b #ffd60a]L[/] [b #00e5ff]Y[/]   [b #ff3b3b]B[/] [b #ffd60a]R[/] [b #00e5ff]A[/] [b #9b5cff]I[/] [b #ff3b3b]N[/]   [b #00e5ff]L[/] [b #9b5cff]A[/] [b #ff3b3b]B[/]', id='logo')
            yield Static(INTRO, id='intro')
            yield LoadingIndicator(id='spin')
            yield Static(f'[{DIM}]Waking the brain: loading 15 million connections…[/]', id='status')
            yield Button('Start', id='start', disabled=True)

    def ready(self):
        self.query_one('#spin').display = False
        self.query_one('#status', Static).update(f'[{VOID}]The brain is awake.[/]')
        b = self.query_one('#start', Button)
        b.disabled = False
        b.focus()

    @on(Button.Pressed, '#start')
    def start(self):
        self.app.switch_screen(LabScreen(self.app.brain, self.app.map_xy))


class FlyApp(App):
    TITLE = 'Fly Brain Lab'
    CSS = f"""
    Screen {{ background: #0b1026; color: {BONE}; }}
    Loading {{ align: center middle; background: #0b1026; }}
    #introbox {{ width: 96; height: auto; padding: 1 3; border: heavy #00e5ff; background: #121a3d; }}
    #logo {{ content-align: center middle; width: 100%; margin-bottom: 1; }}
    #intro {{ margin-bottom: 1; }}
    #spin {{ height: 1; color: #ff3df2; }}
    #status {{ content-align: center middle; width: 100%; }}
    #start {{ width: 100%; margin-top: 1; background: #2ee86b; color: #001a08; border: tall #2ee86b; text-style: bold; }}
    #start:hover {{ background: #00e5ff; border: tall #00e5ff; }}
    #start:disabled {{ background: #1c2550; color: {DIM}; border: tall #2a3670; }}

    #top {{ height: 3; background: #1a1250; border-bottom: heavy #ff3df2; padding: 0 1; }}
    #brand {{ width: 1fr; height: 3; content-align: left middle; padding: 0 1; }}
    #clock {{ width: auto; height: 3; content-align: right middle; padding: 0 2; }}
    #pause {{ height: 1; margin-top: 1; border: none; min-width: 10; background: #ffd60a; color: #1a1500; text-style: bold; }}
    #main {{ height: 1fr; }}
    #left {{ width: 38; background: #121a3d; border-right: heavy #3d8bff; padding: 1 1; }}
    .eyebrow {{ color: #00e5ff; margin: 1 0 1 1; text-style: bold; }}
    .act {{ width: 100%; height: 1; border: none; margin-bottom: 1; content-align: left middle; padding: 0 1; text-style: bold; }}
    .act:hover {{ background: #ffffff; color: #0b1026; }}
    .tools {{ height: 2; }}
    .tool {{ width: 1fr; min-width: 4; height: 1; border: none; margin-right: 1; text-style: bold; }}
    .tool.picked {{ background: #ffffff; color: #0b1026; text-style: bold reverse; }}
    #a_sugar {{ background: #ff8c1a; color: #1a0b00; }}
    #a_salt {{ background: #ffd60a; color: #1a1500; }}
    #a_water {{ background: #3d8bff; color: #ffffff; }}
    #a_bitter {{ background: #ff3b3b; color: #ffffff; }}
    #a_scare {{ background: #9b5cff; color: #ffffff; }}
    #a_keep {{ background: #ff3df2; color: #1a0018; }}
    #a_mouth {{ background: #00e5ff; color: #00181c; }}
    #a_glass {{ background: #00c2a8; color: #001a16; }}
    #a_take {{ background: #2ee86b; color: #001a08; }}
    #s_roam {{ background: #2ee86b; color: #001a08; }}
    #s_obstacles {{ background: #ff8c1a; color: #1a0b00; }}
    #s_pain {{ background: #ff3b3b; color: #ffffff; }}
    #s_threat {{ background: #9b5cff; color: #ffffff; }}
    #s_maze {{ background: #00e5ff; color: #00181c; }}
    #s_feast {{ background: #ffd60a; color: #1a1500; }}
    #s_frustrate {{ background: #ff8c1a; color: #1a0b00; }}
    #t_rock {{ background: #8a93c8; color: #0b1026; }}
    #t_glass {{ background: #00c2a8; color: #001a16; }}
    #t_sugar {{ background: #ff8c1a; color: #1a0b00; }}
    #t_bitter {{ background: #ff3b3b; color: #ffffff; }}
    #t_erase {{ background: #d0d4f0; color: #0b1026; }}
    #walk {{ background: #3d8bff; color: #ffffff; }}
    #walk {{ margin-top: 1; }}
    #speed {{ background: #ffd60a; color: #1a1500; }}
    #center {{ width: 1fr; background: #0b1026; }}
    #arena {{ border: heavy #2ee86b; background: #0b1026; }}
    #decide {{ height: 5; }}
    .box {{ width: 1fr; height: 5; border: round #2a3670; padding: 0 1; margin-right: 1; background: #121a3d;
            border-subtitle-color: {DIM}; }}
    #eat {{ border-title-color: #ff8c1a; }}
    #run {{ border-title-color: #ff3b3b; }}
    #joy {{ border-title-color: #ff3df2; }}
    #hurt {{ border-title-color: #ff2e63; }}
    #eat.on {{ border: heavy #ff8c1a; background: #3a1f00; }}
    #run.on {{ border: heavy #ff3b3b; background: #3a0a0a; }}
    #joy.on {{ border: heavy #ff3df2; background: #3a0036; }}
    #hurt.on {{ border: heavy #ff2e63; background: #3a0012; }}
    #frus {{ border-title-color: #ffd60a; }}
    #frus.on {{ border: heavy #ffd60a; background: #3a3000; }}
    #why {{ height: 5; padding: 0 2; }}
    #right {{ width: 56; background: #0f2238; border-left: heavy #ffd60a; padding: 1 1 0 1; }}
    #signals {{ height: 19; }}
    #memory {{ height: 5; }}
    #s_learn {{ background: #2ee86b; color: #001a08; }}
    #a_forget {{ background: #8a93c8; color: #0b1026; }}
    #legend {{ height: 1; }}
    #map {{ border: heavy #9b5cff; background: #070b1c; }}
    Footer {{ background: #1a1250; }}
    FooterKey {{ background: #1a1250; color: {BONE}; }}
    FooterKey .footer-key--key {{ background: #ff3df2; color: #1a0018; text-style: bold; }}
    FooterKey .footer-key--description {{ background: #1a1250; color: {BONE}; }}
    """

    def __init__(self):
        super().__init__()
        self.brain = None
        self.map_xy = None

    def on_mount(self):
        self.push_screen(Loading())
        self.load()

    @work(thread=True)
    def load(self):
        brain = RemoteBrain(odors=ODOR_ORNS)
        xy = brain.positions()
        brain.wait_ready()
        self.call_from_thread(self.loaded, brain, xy)

    def loaded(self, brain, xy):
        self.brain, self.map_xy = brain, xy
        self.screen.ready()


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    app = FlyApp()
    app.run()
    if app.brain:
        app.brain.close()
