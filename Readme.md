<div align="center">

# Fly Brain Lab

**A real fruit fly brain, running live, that you can poke, starve, drug, lesion and train.**

138,639 neurons and ~15 million synapses, wired exactly as in the FlyWire connectome of an adult
*Drosophila*, simulated spike by spike in real time and connected to a fly you can watch.

![The whole brain firing as its sugar, bitter and looming-threat neurons are switched on in turn](docs/brain-firing.gif)

*The live brain as its sugar neurons, then its bitter neurons, then its looming-threat detectors
are switched on (real time). Every dot is a real neuron at its real position. Dim cells are
tinted by brain region; firing cells glow in their circuit's colour (pink = pleasure, red = pain,
orange = senses, green = memory, yellow = decisions) and fade, like calcium imaging.*

</div>

---

There are two ways to use it, both running the same brain:

- **The 3D game** (Godot): a fly in an arena, the live brain beside it, a brain mode for
  optogenetics, drugs, lesions and electrodes, and a checklist of experiments.
- **The terminal lab** (Textual): the same fly on a floor you draw on, with a map of the whole
  brain, in black and white. Lighter, and it runs in any terminal.

## The 3D game

```bash
.venv\Scripts\python play3d.py      # starts the brain server, then the game
```

### The arena

![The 3D arena: the fly eating sugar between a heat lamp and a cold spot](docs/arena.png)

The fly walks on its own. Use the buttons on the left to give it sugar, salt, water or bitter
poison, scare it with a shadow, cover its mouth, put glass in front of food, or bring in a
courting male. Scenes set up the floor for you (obstacle course, pain zone, glass maze, learning
test). With the left mouse button you place rocks, food, drops of vinegar, heat lamps and cold spots.

The bottom bar shows what the brain is doing right now: its feeding neuron (EAT), its escape
neuron (RUN), pleasure, pain, frustration, hunger and sleep need, followed by a plain-language
sentence about why. On the right are the live brain, the firing rates of the command neurons that
drive its body, and the missions.

### The fly's body

![Close-up: the fly walks to sugar on six jointed legs in a tripod gait and reaches out its proboscis to feed](docs/fly-walking.gif)

Each leg has a coxa, femur, tibia and tarsus. Its feet plant on the floor and step in an
alternating tripod (front and hind legs of one side with the middle leg of the other), the gait
real flies use, with longer, faster steps at speed. Its wings fold flat over its back and beat
when it jumps. The male stretches one wing out to sing, and his tail end is dark, as in real
males. It reaches out its proboscis to feed, and when it stands still for a while it grooms,
rubbing its front legs together.

### Brain mode (B)

![Brain mode: drugs and lesions on the left, a sensory neuron inspected and recorded on the right](docs/brain-mode.png)

Press **B** and the brain fills the screen. From here you can:

- **Stimulate** real neuron groups (taste, smell, touch, hearing, wind, light, temperature,
  dopamine, and the command neurons for eating, escaping, walking backward, walking forward and
  steering), or silence them. This is optogenetics.
- **Inspect** any neuron by clicking it: its type, side, transmitter, firing rate and strongest
  inputs and outputs. You can silence that one cell.
- **Record** from up to six neurons with electrodes: live traces, a raster of that cell type, and
  CSV export.
- **Drug** the brain: picrotoxin (low or seizure dose), alcohol, octopamine.
- **Lesion** it: the mushroom bodies (no more learning), all dopamine neurons, the central complex,
  or either optic lobe. Then see which missions stop working.

### Chart mode (C)

![Chart mode, live: the fly is given sugar, scared, then courted by a male, while every chart updates](docs/chart-mode.gif)

*13 seconds of chart mode: the fly eats sugar (eat, pleasure and the sugar and fruity senses rise), is scared by a shadow (an escape spike), then a male arrives (his cVA smell shows under senses).*

Press **C** to track everything at once while you watch the fly act. On the left are a live camera
on the fly and its live brain. On the right:

- **Commands to its body**: the eat, escape, backward, forward, steering and heat/humidity
  command neurons, last 10 s.
- **Feelings**: pleasure, pain, frustration, hunger and sleep need, last 60 s.
- **Regions firing**: the share of each brain region's cells firing right now.
- **Senses**: its taste, touch, shadow, smell and temperature receptors, last 10 s.
- **Whole brain**: a raster of all 138,639 neurons grouped by region, last 10 s.

### Also in the game

| | |
|---|---|
| **Day, night and sleep** | A 4-minute day. A calm fly falls asleep (sooner at night), senses less while asleep, and wakes when disturbed. Keep it awake and it gets sluggish, then sleeps longer to recover. |
| **A courting male** | He follows her and sings. His song reaches her hearing organ and his cVA pheromone her antenna; in this model the song startles her into jumping away. |
| **Learning** | Pair a smell with reward or punishment. Its mushroom body learns, and later it steers toward or away from that smell. It can learn four smells: fruity (sugar), musty (poison), vinegar (drops you place) and the male's cVA (teach her to avoid him). CO2 and mould (geosmin) can't be learned: in this wiring they never reach the mushroom body, as in real flies, where they are hard-wired alarms. |
| **Hunger** | A starved fly's sugar neurons respond more and its bitter neurons less. A full fly stops eating. |
| **Missions** | A checklist of experiments, from "Feed the fly" to "Implant a memory" and "Puppet steering". |

### Controls

| Key / mouse | Action |
|---|---|
| **B** | Brain mode |
| **C** | Chart mode |
| Right-drag | Turn the camera (or the brain, in Brain mode) |
| Wheel | Zoom |
| Left-click | Place the selected tool, or inspect a neuron in Brain mode |
| **V** | Free camera (WASD to fly around) |
| **F** | Follow the fly on / off |
| Arrows | Move the fly by hand |

## The terminal lab

```bash
.venv\Scripts\python fly.py         # best in Windows Terminal
```

<div align="center">

![The terminal lab's start screen](docs/terminal-start.png)

</div>

![The terminal lab: the fly is eating sugar, its pleasure circuits are lit and it is learning that the fruity smell means food](docs/terminal-eating.png)

The same experiments with buttons: give it things, pick a scene, or draw rocks, glass and food
on the floor. The right side shows what it senses (in Hz), how it feels, what it decides, what
its mushroom body has learned, and a map of the whole brain where each block is a patch of
neurons that brightens when they fire. In the shot above the fly has reached the sugar: its
feeding neuron fires at 80 Hz, pleasure is at 71%, and reward dopamine is teaching it that the
fruity smell means food.

## Install (Windows)

```bash
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install brian2 "numpy<2.3" pandas pyarrow joblib rich textual numba
winget install GodotEngine.GodotEngine          # once, for the 3D game
```

Loading the connectome takes about a minute. Brian2 2.9 breaks with NumPy 2.4, hence the pin.

<details>
<summary>Android</summary>

The whole brain runs on the phone: the brain server runs in the app on Python (Chaquopy), and the
step loop is `fastcore.c`, because numba doesn't run on Android. You need Android Studio (its SDK
and its bundled JDK 21), Python 3.13, and Godot's 4.7.2 export templates with Android.

```bash
.venv\Scripts\python -c "import fastbrain; fastbrain.save_npz()"   # once: the connectome as numpy (data/con783.npz)
# once: unzip libs/ from %APPDATA%\Godot\export_templates\4.7.2.stable\android_source.zip into godot\android\build\
Godot_v4.7.2-stable_win64_console.exe --headless --path godot --export-debug Android ../build/flybrain.apk
adb install -r build\flybrain.apk
```

The APK is about 310 MB, 64-bit ARM and x86_64 only. The brain takes about 20 s to load and uses
about 900 MB of RAM. Tapping works, but the keyboard shortcuts and right-drag don't.

</details>

<details>
<summary>Retaking the screenshots</summary>

The game has a test mode that plays itself and saves screenshots
(`python play3d.py -- test brainmode shot=a.png shot=b.png shot=brain.png`; other modes:
`heatlamp`, `male`, `charts`, `freecam`). `-- test brainclip shot=FOLDER` saves 10 frames a second
of the brain alone, which is how the GIF above was made; `-- test chartclip shot=FOLDER` does the same for chart mode.

</details>

## How it works

```
 FlyWire v783 connectome ──> fastbrain.py ──> sim.py ──> server.py ══ TCP/JSON ══> godot/main.gd
 (who connects to whom)      LIF neurons      world,      50 ms of brain          3D arena, fly,
                              in numba         feelings,   time per message         brain, UI
                                               missions
```

- **The neuron model** is the leaky integrate-and-fire model of
  [Shiu et al. 2024](https://www.nature.com/articles/s41586-024-07763-9): every neuron, every synapse,
  0.1 ms time steps, 1.8 ms synaptic delay, Poisson input for stimulated cells.
- **`fastbrain.py`** reproduces the Brian2 reference model spike for spike, but only steps neurons that
  could still reach threshold. Quiet neurons sleep and are fast-forwarded exactly when input arrives.
  That makes it 50-100x faster than Brian2 for everyday stimuli, fast enough for real time.
  `python fastbrain.py` checks it against Brian2.
- **The body is animated, not simulated.** The connectome is the brain only, so walking, eating and
  jumping are triggered by the brain's real command neurons: MN9 (eat), the giant fiber DNp01
  (escape), MDN (backward), DNp09 (forward) and DNa02 (steer). The legs and wings are animation on
  top of that (inverse kinematics and a tripod gait), not a physics model of the fly's body.

## The science, and its limits

What comes straight from the wiring:
sugar driving the feeding neuron, bitter vetoing it, looming shadows driving escape, the spread of
activity after any stimulus, and every partner list in the inspector.

What is added on top, and labelled as such in the game:

- **Smell fix.** 54 antennal-lobe neurons with low-confidence transmitter predictions are treated as
  inhibitory. Without that, any odor floods the brain; with it, 3-6% of Kenyon cells respond, as in a
  real fly.
- **Learning.** Dopamine-gated depression at Kenyon cell to output neuron synapses. The teaching signal is
  delivered directly, because taste barely reaches the dopamine cells in this model. Memories fade
  over time, and meeting a smell with nothing following weakens the memory (extinction).
- **Hunger.** Starved flies' sugar neurons respond more and their bitter neurons less
  (Inagaki et al. 2012, 2014). Modelled as input gain.
- **Pleasure and pain.** We can't ask a fly what it feels. The meters show neurons that fire only for
  good tastes, or only for bitter or a looming threat.
- **Sleep.** Sleep need, falling asleep, the dulled senses and the recovery sleep are rules, not wiring.
  The real sleep-drive (ER5, the R2 ring neurons) and clock neurons (s-LNv, l-LNv, LNd) are driven by
  sleep need and time of day so you can see them, but in this model they barely affect anything else.
- **The male** is scripted. Only her response is the brain: his song drives her hearing organ at about
  360 Hz and her escape neuron to about 60 Hz. Her courtship-decision neurons (pC1, vpoEN) never respond.
- **Frustration.** Not in the wiring at all; a game layer that builds when the brain says eat but
  the mouth is covered.

Known gaps: an its-eye view was tested and dropped. Light reaches the first relay layer of the optic
lobe (L1, L2) and stops there, so pictures cannot drive the motion or looming detectors in this
model. There is no ventral nerve cord and no body feedback, so most senses (heat, wind, most
smells) reach the brain's descending neurons only weakly and cannot move the legs on their own.

## Files

| File | What it is |
|---|---|
| `play3d.py` | Launches the brain server and the Godot game |
| `server.py`, `sim.py` | The game's brain server and simulation (world, brain, missions) |
| `godot/main.gd` | The 3D game, built entirely in code |
| `fastbrain.py`, `fastcore.c` | The fast spiking brain (numba on desktop, C on Android) |
| `android_main.py` | Entry point for the brain server inside the Android app |
| `brain.py` | Neuron atlas (types, sides, regions, positions) and the Brian2 reference model |
| `lab.py` | World rules: food, threats, walking, frustration, hunger (`python lab.py` tests them) |
| `fly.py`, `brainproc.py`, `brainmap.py` | The terminal lab |
| `valence.py` | Builds the pleasure and pain neuron groups |
| `model.py`, `example.ipynb`, `figures.ipynb` | The original model and paper notebooks |

## Built on

This is a fork of [philshiu/Drosophila_brain_model](https://github.com/philshiu/Drosophila_brain_model),
which accompanies *A Drosophila computational brain model reveals sensorimotor processing*
(Shiu et al., Nature 2024; [bioRxiv preprint](https://www.biorxiv.org/content/10.1101/2023.05.02.539144v1)).
The original code, notebooks and instructions for reproducing the paper (including the Colab notebook
and the conda environment) are unchanged in this repository. The connectome is from
[FlyWire](https://flywire.ai/) (Dorkenwald et al. 2024; Schlegel et al. 2024).

<details>
<summary>Original model usage (from the paper repository)</summary>

With the original model you can activate or silence any set of neurons by FlyWire ID and get spike
times and rates back:

- *Activation*: neurons fire Poisson spikes at a fixed rate, modelling optogenetic activation.
- *Silencing*: all synapses to and from those neurons are set to zero.

See [example.ipynb](example.ipynb) for a tutorial ([open in Colab](https://colab.research.google.com/github/philshiu/Drosophila_brain_model/blob/main/example.ipynb)),
[model.py](model.py) for the model and [figures.ipynb](figures.ipynb) for the paper's figures. The raw
paper output is in this [online archive](https://doi.org/10.17617/3.CZODIW).

```bash
conda env create -f environment.yml
```

The paper used FlyWire version 630. For public version 783, change the config:

```python
config = {
    'path_res'  : './results/new',
    'path_comp' : './Completeness_783.csv',
    'path_con'  : './Connectivity_783.parquet',
    'n_proc'    : -1,
}
```

For faster Brian2, follow its [C++ code generation instructions](https://brian2.readthedocs.io/en/stable/introduction/install.html#requirements-for-c-code-generation).

</details>
