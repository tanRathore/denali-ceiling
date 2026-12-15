# DENALI-Ceiling

How well can anything locate a hidden object from one capture of a small single-photon sensor?

[DENALI](https://nikhilbehari.github.io/denali/) (Behari, Rivero, Apostolides, Ghosh, Liang and Raskar, CVPR 2026) is a non-line-of-sight dataset recorded with an ams TMF8828 time-of-flight sensor. The sensor looks at a wall, a gantry moves a retroreflective object the sensor cannot see over a 10 by 10 grid of places, and every scene is captured three times. The paper trains networks to say where the object is. Its best one is off by 4.56 cm.

That number says how well a network does. I wanted the number that comes before it: how well could anything do? The three repeats of every scene measure the sensor's noise directly, with no simulator, so the data can answer that. This repo uses the 3x3 captures to do three things. There are 36,000 of them: 30 shapes, two sizes, lights on and off, 100 places and three repeats, each capture 3 by 3 pixels by 128 time bins.

1. Measure a noise floor, the smallest position error that the photon noise in one capture allows.
2. Split that floor between the arrival times and the nine pixels.
3. Build two estimators without a neural network and compare them with the published networks on the same test captures.

All of it builds on what the authors released: the captures, the gantry positions, their code and their checkpoints.

## Results

Position error in cm, as the root of the mean squared error over both axes. That is the benchmark's measure.

| Test captures | Always the middle | Their 1D CNN | Ten nearest captures | A surface per scan |
|---|---|---|---|---|
| split at random, as in the paper | 10.44 | 4.56 | 3.48 | 3.26 |
| 30 places held out | 10.93 | 4.95 | 4.51 | 3.76 |
| 9 shapes held out | 10.46 | 4.28 | 3.94 | 4.35 |
| trained on 4 inch, tested on 8 inch | 10.46 | 4.77 | 5.57 | 10.17 |

![Their network and two estimators without a network, with the matching test and the noise floor](results/summary_3x3.png)

- **The floor is about 1.2 to 1.4 cm.** That is what the noise in one capture allows when the mean capture at every place is known exactly. The published network is at about three to six times that, depending on object size and lighting.
- **The pixels matter.** With the nine pixels summed, so that only arrival time is left, the floor is 2.2 cm. With the pixels alone it is 5.2 cm. Together they give 1.2 cm, which is 3.4 times the information of time alone.
- **A network is not needed to beat the baseline.** Averaging the places of the ten nearest training captures, in directions scaled by the measured noise, gives 3.48 cm on the paper's split. Fitting a smooth surface to each scan and asking where a new capture fits best gives 3.26 cm, and 3.76 cm on 30 places it has never seen, where the released network gives 4.95. That is a quarter less error.
- **Most of what is left is not noise.** One capture matched against the two other captures of every place in its own scan lands at 2.94 cm. The distance from there to the floor is the price of knowing the scene only from a few captures.
- **The released checkpoints check out.** Run with my own forward pass in NumPy, the checkpoints of the three fixed splits give the seven numbers stored in their files to every printed digit.

![How far apart two places are, where in time the position shows, and the floor over the grid](results/apart_3x3.png)

## How it works

| File | What it does |
|---|---|
| `data.py` | reads the capture folders into one compact file and rebuilds the paper's splits |
| `noise.py` | measures the noise from the three repeats: variance against mean, and how bins move together |
| `apart.py` | how far apart two places are in units of the measured noise, the floor that follows, and a matching test of the floor |
| `lookup.py` | the ten nearest training captures, in the directions where scenes differ by more than noise |
| `locate.py` | a locally linear surface over the grid for every scan, and the place where a new capture fits it best |
| `replay.py`, `theirs.py` | the authors' released checkpoints, read with a restricted unpickler and run with a NumPy forward pass |
| `learn.py` | their 1D CNN retrained with one change at a time, 24 trainings on one GPU |
| `summary.py` | the first figure above |
| `fetch.py`, `nautilus/` | a resumable downloader with a checksum for the 57.6 GB archive, and the Kubernetes jobs that ran it |

The floor comes from the Fisher information about position in each cell of the grid. The noise is not modelled. It is the spread of every bin among the three repeats of a scene, measured separately for each lighting, with the links between neighbouring bins taken out. `apart.py` then checks the formula against something a method really does: it takes one capture, compares it with the mean of the other two at each of the 100 places, and sees where it lands.

`locate.py` has no training loop. For every scan among the training captures it fits the mean capture as a function of place. Its one setting, the width of the fit, is chosen by leaving training places out. A test capture is compared with every surface on a 1 cm grid, and the answer is the average of all places weighted by fit. The settings were fixed on training captures and it ran once on the test captures.

## Run it

The captures are the authors' to give out. Ask for them through the [DENALI project page](https://nikhilbehari.github.io/denali/), and clone their [code](https://github.com/NikhilBehari/denali) for the gantry positions and the checkpoints. `--data` is the folder that holds the `*_NLOSdata` folders.

```bash
git clone https://github.com/NikhilBehari/denali
pip install -r requirements.txt
python noise.py --data /path/to/dataset
python apart.py
python lookup.py
python replay.py
python locate.py
python summary.py
```

The first script writes `data/captures_3x3.npz` and the others read it. Each takes a few minutes on a CPU, and the slowest, `locate.py`, about thirteen. Every number above is in `results/`. `learn.py` also needs PyTorch and a GPU.

## What it does not show

- The floor is a reading of the data and not a proof. It assumes that the capture changes evenly over one 3.65 cm step, which is not quite true, that the object is known, and that the mean capture at every place is known exactly. No method here reaches it.
- The surface estimator models the scans it was given. On shapes it has not seen it is level with the network, and on a size it has not seen it fails.
- The ten in "ten nearest" was fixed after I had seen 1, 3, 5, 10 and 20 on the test captures. From 5 neighbours up, the comparison with the network comes out the same way.
- Before the retraining I wrote down a guess: that averaging over time is what holds the 1D CNN back. By the rule I had set, the 24 trainings do not support it. A version that also gets a clock channel was the best and the steadiest on held-out places (4.33, 4.32 and 4.36 cm in three seeds), but I noticed that after the fact, so it is a lead and not a result.
- A small part of what looks like finding the object is finding the gantry. Scans with nothing on it can still be told apart by place, at about 5% of the strength of scans with an object.
- The figure has a fifth split, with the three repeats of a scene kept together. I could not confirm that my rebuilding of that test set matches the authors', so I do not lean on it.

## Credit

DENALI is the work of Nikhil Behari, Diego Rivero, Luke Apostolides, Suman Ghosh, Paul Pu Liang and Ramesh Raskar. This project exists because they released repeated captures, measured positions, code and checkpoints.

```bibtex
@inproceedings{behari2026denali,
  title     = {{DENALI}: A Dataset Enabling Non-Line-of-Sight Spatial Reasoning with Low-Cost LiDARs},
  author    = {Behari, Nikhil and Rivero, Diego and Apostolides, Luke and Ghosh, Suman and Liang, Paul Pu and Raskar, Ramesh},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2026}
}
```
