"""FLY BRAIN LAB: give a real fruit fly brain things to sense and watch what it decides.

    python fly.py

The brain is the FlyWire v783 connectome as a spiking model (Shiu et al. 2024), via brain.py.
"""
import sys

from textual.app import App, ComposeResult
from textual.filter import Monochrome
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
    CSS = """
    Screen { background: #000000; color: #e8e8e8; }
    Loading { align: center middle; background: #000000; }
    #introbox { width: 96; height: auto; padding: 1 3; border: round #5a5a5a; background: #000000; }
    #logo { content-align: center middle; width: 100%; margin-bottom: 1; }
    #intro { margin-bottom: 1; }
    #spin { height: 1; color: #ffffff; }
    #status { content-align: center middle; width: 100%; }
    #start { width: 100%; margin-top: 1; background: #ffffff; color: #000000; border: none; text-style: bold; }
    #start:hover { background: #bdbdbd; }
    #start:disabled { background: #1a1a1a; color: #6a6a6a; }

    #top { height: 3; background: #000000; border-bottom: solid #3a3a3a; padding: 0 1; }
    #brand { width: 1fr; height: 3; content-align: left middle; padding: 0 1; }
    #clock { width: auto; height: 3; content-align: right middle; padding: 0 2; }
    #pause { height: 1; margin-top: 1; border: none; min-width: 10; background: #ffffff; color: #000000; text-style: bold; }
    #main { height: 1fr; }
    #left { width: 38; background: #000000; border-right: solid #3a3a3a; padding: 1 1; }
    .eyebrow { color: #8a8a8a; margin: 1 0 1 1; text-style: bold; }
    Button { background: #161616; color: #e8e8e8; }
    .act { width: 100%; height: 1; border: none; margin-bottom: 1; content-align: left middle; padding: 0 1; }
    .act:hover, .tool:hover { background: #ffffff; color: #000000; }
    .tools { height: 2; }
    .tool { width: 1fr; min-width: 4; height: 1; border: none; margin-right: 1; }
    .tool.picked { background: #ffffff; color: #000000; text-style: bold; }
    #walk { margin-top: 1; }
    #center { width: 1fr; background: #000000; }
    #arena { border: round #3a3a3a; background: #000000; }
    #decide { height: 5; }
    .box { width: 1fr; height: 5; border: round #2a2a2a; padding: 0 1; margin-right: 1; background: #000000;
           border-title-color: #8a8a8a; border-subtitle-color: #5a5a5a; }
    .box.on { border: heavy #ffffff; border-title-color: #ffffff; background: #141414; }
    #why { height: 5; padding: 0 2; }
    #right { width: 56; background: #000000; border-left: solid #3a3a3a; padding: 1 1 0 1; }
    #signals { height: 19; }
    #memory { height: 5; }
    #legend { height: 2; }
    #map { border: round #3a3a3a; background: #000000; }
    Footer { background: #000000; }
    FooterKey { background: #000000; color: #e8e8e8; }
    FooterKey .footer-key--key { background: #ffffff; color: #000000; text-style: bold; }
    FooterKey .footer-key--description { background: #000000; color: #8a8a8a; }
    """

    def get_line_filters(self):
        return [*super().get_line_filters(), Monochrome()]   # black and white: every colour drawn as its brightness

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
