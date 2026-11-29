[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/philshiu/Drosophila_brain_model/blob/main/example.ipynb)

# Model for the _Drosophila_ brain
Activate and silence neurons in a computational model based on the
fruit fly connectome

# Paper
This repository accompanies the paper 
[A leaky integrate-and-fire computational model based on the connectome of the entire adult Drosophila brain reveals insights into sensorimotor processing](https://www.biorxiv.org/content/10.1101/2023.05.02.539144v1).
It includes all code necessary to reproduce the data presented there.
[figures.ipynb](figures.ipynb) contains the code used to perform the calculations.
However, the raw output of the model is several GB and therefore not posted on github.
Instead, it can be found in this [online archive](https://doi.org/10.17617/3.CZODIW).


# Usage
With this computational model,
one can manipulate the neural activity of a set of _Drosophila_ neurons, which can be addressed via their [Flywire](https://flywire.ai/) ID.
The output of the model is the spike times and rates of all affected neurons.

Two types of manipulations are currently implemented:
- *Activation*:
Neurons can be activated at a fixed frequency to model optogenetic activation.
This triggers Poisson spiking in the target neurons. 
Two sets of neurons with distinct frequencies can be defined.
- *Silencing*:
In addition to activation, a different set of neurons can be silenced to model optogenetic silencing.
This sets all synaptic connections to and from those neurons to zero.

See [example.ipynb](example.ipynb) for a tutorial and a more detailed explanation
The actual model resides in [model.py](model.py).
Some helper functions are provided by [utils.py](utils.py).

# Installation
The Drosophila brain model can be run on Mac, Windows or Unix, and installation should take 10 minutes.
## Quick Start
To begin using the model without a local install, click on the _Open In Colab_ badge at the top of this README. Note that simulations can take substantially longer to run on Google Colab than on a local installation, depending on the number of CPU cores you have access to.
## via conda
Install in a [Anaconda](https://www.anaconda.com/) environment:
```bash
conda env create -f environment.yml
```
Run using jupyter notebooks as shown in [example.ipynb](example.ipynb) and [figures.ipynb](figures.ipynb).

Note that this may install *Brian 2* with limited performance (see below).

## Brian 2 performance
The model is written in python built using the *Brian 2* simulator.
See the official [Brian 2 documentation](https://brian2.readthedocs.io/en/stable/introduction/install.html) for detailed installation instructions for you system.
Specifically, follow the instructions for [C++ code generation](https://brian2.readthedocs.io/en/stable/introduction/install.html#requirements-for-c-code-generation) to install *Brian 2* with increased performance.

## dependencies
See [environment_full.yml](environment_full.yml) for specific package versions used in the original work.
## Version 783
The code is currently set up for the Flywire version 630, which the paper used. To use public version 783, change the config dictionary:
```python
config = {
    'path_res'  : './results/new',                 # directory to store results
    'path_comp' : './Completeness_783.csv',        # csv of the complete list of Flywire neurons
    'path_con'  : './Connectivity_783.parquet',    # connectivity data
    'n_proc'    : -1,                              # number of CPU cores (-1: use all)
}

# Live terminal monitor (this fork)
```
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install brian2 "numpy<2.3" pandas pyarrow joblib rich textual numba
.venv\Scripts\python monitor.py            # live: [s] sugar on/off, [+/-] rate, [q] quit
.venv\Scripts\python monitor.py --check    # headless: fails unless MN9 fires on sugar
.venv\Scripts\python run_sugar.py 3 3      # original batch experiment: 3 trials, 3 cores
```
Brian2 2.9 crashes with NumPy 2.4, hence the pin. Loading the connectome takes 1-2 minutes.

# Fly Brain Lab
```
.venv\Scripts\python fly.py        # the app
.venv\Scripts\python lab.py        # tests the world rules (no brain needed)
.venv\Scripts\python valence.py    # rebuilds the pleasure/pain neuron groups (data/valence.npz)
```
The fly walks around on its own (a simple built-in walking pattern: the model is the brain only,
with no leg circuitry), and its real brain decides when to override it:
**EAT** (MN9 fires while food touches it: it stops and eats), **RUN** (giant fiber DNp01: it jumps
away), **PAIN** (its pain circuits light up on bitter: it turns away), **TOUCH** (head-bristle
neurons fire after a bump: it backs off).

Give it sugar, salt, water or bitter poison, scare it once or keep scaring it, cover its mouth,
put glass in front of its food, draw rocks/glass/food on the floor, or pick a scene (obstacle
course, pain zone, constant threat, glass maze, mixed buffet).

**Fast brain** (fastbrain.py): the same model as the Brian2 one (same equations, wiring, time step,
delays, refractory rule and Poisson drive) but only neurons away from rest are simulated, in a
numba-compiled loop: ~30x faster than Brian2 for everyday stimuli, so the Lab runs in real time.
`python fastbrain.py` checks it against Brian2 on seven stimuli. (Brian2 ignores synaptic input that
arrives while a neuron is refractory; the fast brain does the same.)

The brain runs in its own process (brainproc.py) so the window and the fly's walking never wait
on it; the fly walks between brain updates (Speed button: slow / normal / fast) and pauses whenever
it touches something new or bumps into something, so its brain gets to react.

**Smell** (fastbrain `fix_smell=True`, used by the Lab): with the published signs any odor input
floods the antennal lobe (~8,400 neurons, 65% of Kenyon cells). The cause is 54 antennal-lobe local
neurons whose low-confidence transmitter prediction is serotonin/dopamine/octopamine, which the
model counts as excitatory; most of these cells are GABAergic. Re-signing them as inhibitory gives
odor-specific responses (3-6% of Kenyon cells active, like a real fly) and also removes the
low-salt runaway, while sugar->feeding, the bitter veto and looming->escape are unchanged.

**Learning** (fastbrain `enable_learning`): dopamine-gated depression of Kenyon cell -> mushroom body
output neuron synapses, compartment by compartment. Output neurons wired mainly to punishment
dopamine cells (PPL1) count as approach-promoting, those wired mainly to reward cells (PAM) as
avoidance-promoting (from the connectome). In the Lab, sugar smells fruity and poison smells musty;
tasting sugar/bitter delivers the reward/punishment teaching signal (in real flies taste drives these
dopamine cells; in this model that path is too weak, so it is delivered directly). After one encounter
the fly turns away from the musty smell before touching the poison. Memories fade slowly; "Forget
everything it learned" wipes them. Try the "Learning test" scene twice.

**Fatigue** (fastbrain `fatigue_mv`): optional spike-frequency adaptation. Tested as a fix for the
smell runaway; it is not one (it weakens feeding and escape first), so the Lab leaves it off.

**Frustration** (an added layer; the wiring itself has no frustration): it builds while the brain
commands EAT but the mouth is covered, and with every bump into an obstacle. A frustrated fly is
restless (turns more), pays less attention to taste (its taste input is turned down by up to 60%,
so you can watch the brain's EAT command fade), and at 80% it gives up and walks away for a while.
It cools down when the fly eats or nothing bothers it. Try the "Frustration test" scene.

**Pleasure / pain**: we can't ask a fly what it feels. valence.py finds the neurons that fire only
for good tastes (420) and only for bitter (78) or a looming threat (820); the meters show how lit
those are. The dopamine reward/punishment cells (PAM/PPL1) aren't used: in this model taste only
reaches them when the whole brain floods. Smell and heat are left out for the same reason.

The earlier puzzle game is kept at git tag `puzzle-version`.

# Fly Brain Lab 3D (Godot game)
```
winget install GodotEngine.GodotEngine      # once
.venv\Scripts\python play3d.py              # starts the brain server, then the game
```
`server.py` runs the fly's world and its real brain (sim.py = lab.World + fastbrain + feelings +
learning + missions) and streams state over 127.0.0.1:47800, one JSON line per 50 ms of brain time.
`godot/main.gd` draws it: a 3D arena, an animated fly (tripod gait, fluttering wings, proboscis, escape
hop), food, poison, glass, rocks, smell clouds, a swooping shadow, meters, a Missions checklist with
points and confetti, and a 3D brain of all 138,639 neurons at their real positions lighting up live.
Right-drag turns the camera, wheel zooms, F toggles following the fly, arrows move it.

**Lazy updating** (fastbrain): a neuron is stepped only while it could still reach threshold; otherwise
it sleeps and is fast-forwarded with the exact solution when input arrives. Same results as before
(identical spike counts), 50-100x faster than Brian2 on everyday stimuli; the game runs in real time.

**Brain mode** (B): the brain fills the screen as a ghost of 138,639 points tinted by real region (optic
lobes, central brain, sensory, visual projection, descending...); firing neurons glow in their circuit's
colour and fade. Right-drag turns it, wheel zooms, a live camera on the fly sits in the corner.
**Optogenetics** (Brain mode, left): switch real neuron groups on or silence them: taste, smell, touch and
looming senses, reward/punishment dopamine (delivered as the learning signal), the feeding motor neuron
MN9 and the escape neuron (giant fiber). Silenced neurons cannot fire and their outputs carry nothing.
The brain's own commands now act directly: an active escape neuron makes the fly jump with no threat, an
active feeding command makes it reach out its proboscis even with no food. A brain-events feed logs
what happens. New missions: Remote control, Phantom taste, Implant a memory.

**More of the brain**: stimulate heat, cold, moist and dry air sensors, hearing and wind/gravity (Johnston
organ), photoreceptors, and CO2, geosmin, cVA and acid smell receptors. Walking command neurons drive the
fly: MDN walks it backward, DNp09 forward, the left or right DNa02 steers. Hunger rises over time and falls
as it eats; a starved fly's sugar neurons respond more and its bitter ones less (Inagaki 2012, 2014).
"Commands to its body" shows the descending neurons live. Click any neuron in Brain mode to see its type,
region, chemical, firing rate and strongest partners, and silence that one cell. Place heat lamps and cold
spots on the floor: the antenna facing them feels it more. Limits: few natural senses reach the walking
commands (no ventral nerve cord, no body feedback), and temperature is sensed but does not move the legs.
