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
  [b #f06aa8]PLEASURE[/]   circuits that light up only for good things (sugar, salt).
  [b #e8476b]PAIN[/]       circuits that light up only for bad things (bitter, a threat).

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
    Screen {{ background: #fbf7ff; color: {BONE}; }}
    Loading {{ align: center middle; background: #f6f0ff; }}
    #introbox {{ width: 96; height: auto; padding: 1 3; border: round {VOID}; background: #ffffff; }}
    #logo {{ content-align: center middle; width: 100%; margin-bottom: 1; }}
    #intro {{ margin-bottom: 1; }}
    #spin {{ height: 1; color: {VOID}; }}
    #status {{ content-align: center middle; width: 100%; }}
    #start {{ width: 100%; margin-top: 1; background: {VOID}; color: #ffffff; border: tall {VOID}; text-style: bold; }}
    #start:hover {{ background: #9688f0; }}
    #start:disabled {{ background: #ece6f5; color: {DIM}; border: tall #ddd3ee; }}

    #top {{ height: 3; background: #efe7ff; border-bottom: solid #d9ccf5; padding: 0 1; }}
    #brand {{ width: 1fr; height: 3; content-align: left middle; padding: 0 1; }}
    #clock {{ width: auto; height: 3; content-align: right middle; padding: 0 2; }}
    #pause {{ height: 1; margin-top: 1; border: none; min-width: 10; background: #d9ccf5; color: #4b3a99; text-style: bold; }}
    #main {{ height: 1fr; }}
    #left {{ width: 38; background: #fff2f7; border-right: solid #f5d3e2; padding: 1 1; }}
    .eyebrow {{ color: #b07aa0; margin: 1 0 1 1; text-style: bold; }}
    .act {{ width: 100%; height: 1; border: none; margin-bottom: 1; background: #f3eefa; color: {BONE};
            content-align: left middle; padding: 0 1; text-style: bold; }}
    .act.food {{ background: #ffe6c8; color: #9a5512; }}
    .act.danger {{ background: #ffd8de; color: #a8284a; }}
    .act.ctl {{ background: #e5ddff; color: #4b3a99; }}
    .act.scene {{ background: #d5f4e3; color: #1f6b45; }}
    .act:hover {{ background: {VOID}; color: #ffffff; }}
    .tools {{ height: 2; }}
    .tool {{ width: 1fr; min-width: 4; height: 1; border: none; margin-right: 1; background: #fbe9d7; color: #7a5a3a; }}
    .tool.picked {{ background: {AMBER}; color: #ffffff; text-style: bold; }}
    #walk {{ margin-top: 1; }}
    #center {{ width: 1fr; background: #fbf7ff; }}
    #arena {{ border: round #d9ccf5; background: #fbf7ff; }}
    #decide {{ height: 5; }}
    .box {{ width: 1fr; height: 5; border: round #e2d8f2; padding: 0 1; margin-right: 1; background: #ffffff;
            border-title-color: {DIM}; border-subtitle-color: #b9afc9; }}
    #eat.on {{ border: round {AMBER}; background: #fff0de; border-title-color: {AMBER}; }}
    #run.on {{ border: round {BLOOD}; background: #ffe5e5; border-title-color: {BLOOD}; }}
    #joy.on {{ border: round #f06aa8; background: #ffe8f3; border-title-color: #f06aa8; }}
    #hurt.on {{ border: round #e8476b; background: #ffe3e8; border-title-color: #e8476b; }}
    #why {{ height: 5; padding: 0 2; }}
    #right {{ width: 56; background: #eef6ff; border-left: solid #cfe2f7; padding: 1 1 0 1; }}
    #signals {{ height: 17; }}
    #legend {{ height: 1; }}
    #map {{ border: round #cfe2f7; background: #fbfdff; }}
    Footer {{ background: #efe7ff; }}
    FooterKey {{ background: #efe7ff; color: {BONE}; }}
    FooterKey .footer-key--key {{ background: #efe7ff; color: {VOID}; text-style: bold; }}
    FooterKey .footer-key--description {{ background: #efe7ff; color: {BONE}; }}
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
