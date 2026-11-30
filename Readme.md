<div align="center">

# Fly Brain Lab

**A real fruit fly brain, running live, that you can poke, starve, drug, lesion and train.**

138,639 neurons and ~15 million synapses, wired exactly as in the FlyWire connectome of an adult
*Drosophila*, simulated spike by spike in real time and connected to a fly you can watch in 3D.

![Brain mode: the whole brain at real neuron positions, with the neuron inspector open](docs/brain-mode.png)

</div>

---

## What you can do

| | |
|---|---|
| **Watch it think** | Every neuron sits at its real position, tinted by brain region. Firing cells glow in their circuit's colour and fade, like calcium imaging. |
| **Feed it, scare it, frustrate it** | Sugar, salt, water, bitter poison, swooping shadows, a covered mouth, glass in front of food, rocks, heat lamps and cold spots. |
| **Optogenetics** | Switch real neuron groups on or silence them: taste, smell, touch, hearing, wind, light, temperature, dopamine, and the command neurons for eating, escaping, walking backward, walking forward and steering. |
| **Inspect any neuron** | Click a cell to see its type, region, transmitter, firing rate and strongest inputs and outputs, then silence that single neuron. |
| **Drug it** | Picrotoxin (low dose, or a seizure dose that floods the brain with activity), alcohol and octopamine change whole-brain excitation, inhibition and sensory gain. |
| **Lesion it** | Remove the mushroom bodies (no more learning), all dopamine neurons, the central complex, or either optic lobe, and see which missions break. |
| **Record from it** | Put electrodes on up to six neurons: live firing traces, a raster of that cell type, and CSV export for your own analysis. |
| **Day, night and sleep** | A 4-minute day. A calm fly falls asleep (sooner at night), senses less while asleep, and wakes when disturbed. Keep it awake and it gets sluggish, then sleeps longer to recover. Its R2 sleep-drive neurons and its morning and evening clock neurons are driven along with it. |
| **A courting male** | Bring in a male who follows her and sings. His song reaches her hearing organ and his cVA pheromone her antenna; in this model the song startles her into jumping away. |
| **Teach it** | Pair smells with reward or punishment. Its mushroom body learns, and it will steer toward or away from that smell later. |
| **Feelings, carefully** | Pleasure and pain meters read out neurons that fire only for good or only for bad stimuli. Hunger changes how its taste neurons respond. |
| **Missions** | A checklist of experiments to try, from "Feed the fly" to "Implant a memory" and "Puppet steering". |

<div align="center">

![The 3D arena: the fly eating sugar between a heat lamp and a cold spot](docs/arena.png)

</div>

## Quick start (Windows)

```bash
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install brian2 "numpy<2.3" pandas pyarrow joblib rich textual numba
winget install GodotEngine.GodotEngine          # once, for the 3D game

.venv\Scripts\python play3d.py                  # the 3D game (starts the brain server for you)
.venv\Scripts\python fly.py                     # the terminal version of the lab
```

Loading the connectome takes about a minute. Brian2 2.9 breaks with NumPy 2.4, hence the pin.

### Android

The whole brain runs on the phone: the brain server runs in the app on Python (Chaquopy), and
the step loop is `fastcore.c`, because numba doesn't run on Android.
You need Android Studio (its SDK and its bundled JDK 21), Python 3.13, and Godot's 4.7.2 export
templates with Android.

```bash
.venv\Scripts\python -c "import fastbrain; fastbrain.save_npz()"   # once: the connectome as numpy (data/con783.npz)
# once: unzip libs/ from %APPDATA%\Godot\export_templates\4.7.2.stable\android_source.zip into godot\android\build\
Godot_v4.7.2-stable_win64_console.exe --headless --path godot --export-debug Android ../build/flybrain.apk
adb install -r build\flybrain.apk
```

The APK is about 310 MB, 64-bit ARM and x86_64 only. The brain takes about 20 s to load and uses about 900 MB of RAM.
The game is still built for a mouse and keyboard: tapping works, but the keyboard shortcuts and right-drag don't.

### Controls (3D game)

| Key / mouse | Action |
|---|---|
| **B** | Brain mode: big brain, stimulation panel, neuron inspector |
| Right-drag | Turn the camera (or the brain, in Brain mode) |
| Wheel | Zoom |
| Left-click | Place the selected tool on the floor, or inspect a neuron in Brain mode |
| **C** | Free camera (WASD to fly around) |
| **F** | Follow the fly on / off |
| Arrows | Move the fly by hand |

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
- **The body is simple on purpose.** The connectome is the brain only, so walking, eating and jumping
  are triggered by the brain's real command neurons: MN9 (eat), the giant fiber DNp01 (escape), MDN
  (backward), DNp09 (forward) and DNa02 (steer).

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
| `fastbrain.py` | The fast spiking brain |
| `brain.py` | Neuron atlas (types, sides, regions, positions) and the Brian2 reference model |
| `lab.py` | World rules: food, threats, walking, frustration, hunger (`python lab.py` tests them) |
| `fly.py`, `brainproc.py`, `brainmap.py` | The terminal version of the lab |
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
