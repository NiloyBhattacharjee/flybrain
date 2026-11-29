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

from brain import Brain                      # import on the main thread: brian2 installs a SIGINT handler on import
from brian2.utils.logger import BrianLogger
from brainmap import VOID, AMBER, BONE, DIM, BLOOD
from lab import LabScreen

BrianLogger.log_level_error()                # keep brian's warnings off the screen

INTRO = f"""This is a real fruit fly's brain: [b]138,639 neurons[/], each one wired exactly as in a real fly.

It walks around on its own. You give it things, put obstacles in its way, scare it.
It senses them, and its brain decides what to do. Nothing is scripted.

Watch four things:
  [b {AMBER}]EAT?[/]       its feeding neuron. When it fires, it stops and eats.
  [b {BLOOD}]RUN?[/]       its escape neuron. When it fires, it jumps away.
  [b #ff6fae]PLEASURE[/]   circuits that light up only for good things (sugar, salt).
  [b #ff4d4d]PAIN[/]       circuits that light up only for bad things (bitter, a threat).

[{DIM}]Its walking is a simple built-in pattern (this is a brain model, with no leg circuitry);
the brain decides when it stops, eats, flees, turns away from pain or backs off an obstacle.[/]"""


class Loading(Screen):
    def compose(self) -> ComposeResult:
        with Vertical(id='introbox'):
            yield Static(f'[b {VOID}]F L Y   B R A I N   L A B[/]', id='logo')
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
    Screen {{ background: #0c0a08; color: {BONE}; }}
    Loading {{ align: center middle; }}
    #introbox {{ width: 96; height: auto; padding: 1 3; border: round {VOID}; background: #14110e; }}
    #logo {{ content-align: center middle; width: 100%; margin-bottom: 1; }}
    #intro {{ margin-bottom: 1; }}
    #spin {{ height: 1; color: {VOID}; }}
    #status {{ content-align: center middle; width: 100%; }}
    #start {{ width: 100%; margin-top: 1; background: {VOID}; color: #0c0a08; border: tall {VOID}; text-style: bold; }}
    #start:disabled {{ background: #1b1713; color: {DIM}; border: tall #2d2620; }}

    #top {{ height: 3; background: #14110e; border-bottom: solid #2d2620; padding: 0 1; }}
    #brand {{ width: 1fr; height: 3; content-align: left middle; padding: 0 1; }}
    #clock {{ width: auto; height: 3; content-align: right middle; padding: 0 2; }}
    #pause {{ height: 1; margin-top: 1; border: none; min-width: 10; background: #1b1713; color: {BONE}; }}
    #main {{ height: 1fr; }}
    #left {{ width: 38; background: #14110e; border-right: solid #2d2620; padding: 1 1; }}
    .eyebrow {{ color: {DIM}; margin: 1 0 1 1; }}
    .act {{ width: 100%; height: 1; border: none; margin-bottom: 1; background: #1b1713; color: {BONE};
            content-align: left middle; padding: 0 1; text-style: bold; }}
    .act.food {{ background: #2e2210; color: {AMBER}; }}
    .act.danger {{ background: #2e1414; color: #ff8a80; }}
    .act.ctl {{ background: #1e1b26; color: #c9b8ff; }}
    .act.scene {{ background: #142019; color: #9fe0b0; }}
    .act:hover {{ background: #3a2f78; color: {BONE}; }}
    .tools {{ height: 2; }}
    .tool {{ width: 1fr; min-width: 4; height: 1; border: none; margin-right: 1; background: #1b1713; color: {BONE}; }}
    .tool.picked {{ background: {AMBER}; color: #0c0a08; text-style: bold; }}
    #walk {{ margin-top: 1; }}
    #center {{ width: 1fr; }}
    #arena {{ border: round #3a3226; border-title-color: {DIM}; }}
    #decide {{ height: 5; }}
    .box {{ width: 1fr; height: 5; border: round #2d2620; padding: 0 1; margin-right: 1;
            border-title-color: {DIM}; border-subtitle-color: #5a5045; }}
    #eat.on {{ border: round {AMBER}; background: #21180a; border-title-color: {AMBER}; }}
    #run.on {{ border: round {BLOOD}; background: #221010; border-title-color: {BLOOD}; }}
    #joy.on {{ border: round #ff6fae; background: #22101a; border-title-color: #ff6fae; }}
    #hurt.on {{ border: round #ff4d4d; background: #240c0c; border-title-color: #ff4d4d; }}
    #why {{ height: 5; padding: 0 2; }}
    #right {{ width: 56; background: #14110e; border-left: solid #2d2620; padding: 1 1 0 1; }}
    #signals {{ height: 17; }}
    #legend {{ height: 1; }}
    #map {{ border: round #2d2620; }}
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
        brain = Brain()
        xy = brain.positions()
        self.call_from_thread(self.loaded, brain, xy)

    def loaded(self, brain, xy):
        self.brain, self.map_xy = brain, xy
        self.screen.ready()


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    FlyApp().run()
