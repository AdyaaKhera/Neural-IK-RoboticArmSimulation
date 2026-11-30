<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0b1d3a,50:1e3a8a,100:6d28d9&height=220&section=header&text=Neural%20IK&fontSize=80&fontColor=ffffff&fontAlignY=38&desc=Neural%20Inverse%20Kinematics%20for%20a%202-Link%20Planar%20Arm&descAlignY=60&descSize=18&animation=fadeIn" width="100%" alt="Neural IK banner"/>

<a href="https://github.com/AdyaaKhera/Neural-IK-RoboticArmSimulation">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=20&pause=1000&color=6D28D9&center=true&vCenter=true&width=640&lines=Learned+inverse+kinematics+with+an+MLP;Synthetic+dataset+from+forward+kinematics;Click-to-target+interactive+simulation;Interpolated+arm+motion+in+Matplotlib;Reachability+and+ground-level+checks" alt="Neural IK capabilities" />
</a>

<br/>

![Python](https://img.shields.io/badge/Python-3-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/Model-PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Simulation-Matplotlib-11557C?style=for-the-badge)
![CSV](https://img.shields.io/badge/Dataset-CSV-6D28D9?style=for-the-badge)

**[Demonstration](#demonstration)** · **[Pipeline](#system-pipeline)** · **[Model](#model-architecture)** · **[Setup](#installation-and-setup)** · **[Limitations](#limitations)** · **[Troubleshooting](#troubleshooting)**

</div>

---

## Overview

> **Neural IK** is a simulation of a two-link planar robotic arm in which a multilayer perceptron (MLP) learns the inverse kinematics mapping from an end-effector target `(x, y)` to the joint angles `(θ₁, θ₂)`. The training data is generated synthetically from the arm's forward kinematics, and the trained network drives an interactive Matplotlib simulation in which the user selects a target with the mouse and the arm moves to the predicted pose.

<table>
<tr>
<td align="center" width="20%"><b>Learned inverse kinematics</b><br/><sub>A four-layer MLP predicts θ₁ and θ₂ from a target position</sub></td>
<td align="center" width="20%"><b>Synthetic dataset</b><br/><sub>10,000 samples generated from forward kinematics</sub></td>
<td align="center" width="20%"><b>Interactive targeting</b><br/><sub>Clicking within the plot sets a new end-effector target</sub></td>
<td align="center" width="20%"><b>Smooth motion</b><br/><sub>Joint angles are interpolated over 20 frames per move</sub></td>
<td align="center" width="20%"><b>Input validation</b><br/><sub>Targets below ground level or beyond reach are rejected</sub></td>
</tr>
</table>

---

## Demonstration

<div align="center">

<img src="media/final%20result.png" width="70%" alt="Interactive simulation showing the arm reaching a selected target with joint angle annotations"/>

<sub>The interactive simulation. Each selected target is printed to the terminal together with the predicted joint angles.</sub>

<br/><br/>

**[View the full demonstration video](media/project%20display%20video.mp4)**

<sub>The video is stored in the repository at <code>media/project display video.mp4</code>.</sub>

</div>

---

## System Pipeline

The project is organized as three scripts that are executed in sequence. The training script, `inverse_model.py`, also hosts the interactive simulation; the model is trained in memory each time the script runs and is not saved to disk.

```mermaid
flowchart LR
    FK["forward_kinematics.py<br/>fdotk(θ₁, θ₂)"] --> GEN["dataset.py<br/>sample joint angles"]
    GEN --> CSV[("data/dataset.csv<br/>10,000 rows")]
    CSV -.-> VIS["plot_dataset.py<br/>workspace scatter plot"]
    CSV --> NORM["Normalization<br/>z-score inputs<br/>min-max targets"]
    NORM --> TRAIN["Training<br/>80 / 20 split<br/>100 epochs"]
    TRAIN --> INF["Inference<br/>predict_plot(x, y)"]
    INF --> SIM["Simulation<br/>plot_arm(...)"]
```

### Interaction Sequence

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant P as Matplotlib Figure
    participant I as predict_plot
    participant M as MLP
    participant A as plot_arm

    U->>P: Click at (x, y)
    P->>I: onclick passes target
    I->>I: Check y ≥ 0 and distance ≤ 200
    alt Target rejected
        I-->>P: Red marker and title message
    else Target accepted
        I->>M: Normalized (x, y)
        M-->>I: Normalized (θ₁, θ₂)
        I->>I: Denormalize and clamp angles
        I->>A: θ₁, θ₂, previous angles
        A-->>P: 20 interpolated frames, then angle arcs and labels
    end
```

---

## Arm Kinematics

The arm consists of two links of equal length, both anchored at the origin. Angles are expressed in degrees; θ₁ is measured from the positive x-axis, and θ₂ is measured relative to the first link.

| Parameter | Value | Source |
|:--|:--|:--|
| Link 1 length | `100` units | `forward_kinematics.py` (`link1`) |
| Link 2 length | `100` units | `forward_kinematics.py` (`link2`) |
| Maximum reach | `200` units | `link1 + link2` |
| Minimum reach used by the check | `0` units | `abs(link1 - link2)` |

The forward kinematics implemented in `fdotk` are:

```text
x = L1 · cos(θ₁) + L2 · cos(θ₁ + θ₂)
y = L1 · sin(θ₁) + L2 · sin(θ₁ + θ₂)
```

---

## Dataset Generation

`dataset.py` samples random joint angles, computes the corresponding end-effector position with `fdotk`, and writes accepted samples to `data/dataset.csv` with the header `x, y, theta1, theta2`.

```mermaid
flowchart LR
    S["Sample θ₁ ∈ [0, 90]<br/>θ₂ ∈ [-90, 0]"] --> F["Compute (x, y)<br/>with fdotk"]
    F --> C{"y ≥ 0?"}
    C -- yes --> W["Write row<br/>count + 1"]
    C -- no --> D["Discard"]
    W --> L{"count < 10,000 and<br/>attempts < 50,000?"}
    D --> L
    L -- yes --> S
    L -- no --> E(["Stop"])
```

| Setting | Value |
|:--|:--|
| θ₁ sampling range | Uniform, `0°` to `90°` |
| θ₂ sampling range | Uniform, `-90°` to `0°` (elbow-up configuration) |
| Acceptance condition | End-effector `y ≥ 0` |
| Target sample count | `10,000` |
| Maximum attempts | `50,000` |
| Committed dataset | `data/dataset.csv`, 10,000 rows plus header |

Because θ₂ is restricted to the interval from -90° to 0°, the distance from the base to the end-effector in the committed dataset lies between approximately 141.4 units (100·√2) and 200 units, and all samples lie in the first quadrant. The script uses Python's `random` module without a fixed seed, so regenerating the dataset produces a different set of samples.

---

## Model Architecture

`inverse_model.py` defines `InverseKinematicsModel`, a fully connected network built with `nn.Sequential`.

```mermaid
flowchart LR
    IN(["Input<br/>(x, y)<br/>2"]) --> L1["Linear<br/>2 → 64"] --> R1["ReLU"]
    R1 --> L2["Linear<br/>64 → 128"] --> R2["ReLU"]
    R2 --> L3["Linear<br/>128 → 64"] --> R3["ReLU"]
    R3 --> L4["Linear<br/>64 → 2"] --> OUT(["Output<br/>(θ₁, θ₂)<br/>2"])
```

### Training Configuration

| Hyperparameter | Value |
|:--|:--|
| Input normalization | Z-score per coordinate (mean and standard deviation of the full dataset) |
| Target normalization | Min-max scaling per angle to the interval `[0, 1]` |
| Train / test split | `80%` / `20%` via `random_split` |
| Batch size | `64` (training batches are shuffled) |
| Loss function | Mean squared error (`nn.MSELoss`) |
| Optimizer | Adam |
| Learning rate | `0.001` |
| Epochs | `100` |
| Logging | Average training loss printed every 10 epochs; test loss printed once after training |

The reported losses are mean squared errors on the min-max normalized angles; the code does not compute an error in degrees or an end-effector position error.

<details>
<summary><b>Training output from a development run</b></summary>
<br/>

<div align="center">
<img src="media/model%20training%20and%20test.png" width="70%" alt="Terminal output showing training loss per ten epochs and the final test loss"/>
</div>

<sub>Results vary between runs because the dataset split, weight initialization, and batch order are not seeded.</sub>

</details>

---

## Inference and Simulation

When a point inside the plot is selected, `onclick` passes it to `predict_plot`, which applies the following steps:

| Step | Behavior |
|:--|:--|
| 1. Ground check | If `y < 0`, the point is marked in red, the title is set to "Below Ground Level", and no motion occurs. |
| 2. Reach check | If the distance from the origin exceeds `200` (or is below `0`), the point is marked in red, the title is set to "target unreachable", and no motion occurs. |
| 3. Prediction | The target is normalized with the training statistics and passed through the network. |
| 4. Denormalization | The output is mapped back to degrees using the stored minimum and maximum angles. |
| 5. Clamping | θ₁ is clamped to `[0, 90]` and θ₂ to `[-90, 0]`. |
| 6. Elbow check | If the elbow would lie below `y = 0`, the point is marked in orange and the title is set to "Elbow Below Ground". |
| 7. Animation | `plot_arm` interpolates linearly from the previous angles over 20 steps, pausing 0.01 s per step, then draws the final pose with arcs and labels for θ₁ and θ₂. |

### Simulation Display

| Element | Description |
|:--|:--|
| Plot area | `x` and `y` both range from `0` to `200`, with equal aspect ratio and a grid |
| Arm links | Blue lines, width 3 |
| Joints | Red markers at the base, elbow, and end-effector |
| Angle annotations | Purple arcs and labels for θ₁ (at the base) and θ₂ (at the elbow) |
| Terminal output | The selected coordinates and the predicted angles for each accepted target |

<details>
<summary><b>Additional screenshots from development</b></summary>
<br/>

<div align="center">

<img src="media/target%20unreachable%20example.png" width="45%" alt="A target outside the arm's reach marked in red"/>
<img src="media/error%20handling%20of%20unexpected%20outcome.png" width="45%" alt="Targets producing an elbow below ground marked in orange"/>

<sub>Left: a target rejected by the reach check. Right: targets rejected by the elbow check during an earlier iteration of the model.</sub>

<br/><br/>

<img src="media/span%20plotted%20in%20matplotlib.png" width="60%" alt="Scatter plot of the dataset workspace"/>

<sub>Workspace scatter plot produced by <code>plot_dataset.py</code>.</sub>

</div>

> [!NOTE]
> These screenshots were captured during development and reflect earlier versions of the dataset constraints and plotting code. In particular, the workspace plot shows a wider region than the one sampled by the current `dataset.py`, and some colors and labels differ from the current simulation.

</details>

---

## Installation and Setup

### Step 1: Create the Environment

```bash
# Clone the repository
git clone https://github.com/AdyaaKhera/Neural-IK-RoboticArmSimulation.git
cd Neural-IK-RoboticArmSimulation

# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install torch matplotlib
```

### Step 2: Run the Scripts

All scripts open `data/dataset.csv` through a relative path and must therefore be run from the repository root.

```bash
# Optional: regenerate the dataset (overwrites data/dataset.csv)
python dataset.py

# Optional: visualize the dataset workspace
python plot_dataset.py

# Train the model and launch the interactive simulation
python inverse_model.py
```

### Step 3: Operate the Simulation

```mermaid
flowchart LR
    A["Run<br/>inverse_model.py"] --> B["Training log<br/>and test loss"] --> C["Figure window<br/>opens"]
    C --> D["Click a target<br/>in the plot"] --> E["Arm animates<br/>to predicted pose"]
    E --> D
```

---

## Limitations

- Only a planar two-link arm with fixed link lengths of 100 units is supported.
- The model is trained exclusively on elbow-up poses with θ₁ between 0° and 90° and θ₂ between -90° and 0°.
- The training data covers only the first-quadrant region between approximately 141.4 and 200 units from the base. The reach check accepts any point within 200 units, so targets closer to the base pass the check but lie outside the training distribution; the predicted pose for such targets will not reach the selected point.
- Predicted angles are not verified against the target with forward kinematics, and no position error is reported.
- The model is retrained every time `inverse_model.py` runs; no trained weights are saved or loaded.
- Dynamics, joint torques, and collisions are not simulated.

---

## Troubleshooting

<details>
<summary><b>FileNotFoundError for data/dataset.csv</b></summary>

- Run the scripts from the repository root, because the dataset path is relative.
- If the file has been deleted, regenerate it with `python dataset.py`. The `data/` directory must exist.
</details>

<details>
<summary><b>The figure window does not open or does not respond to clicks</b></summary>

- The figure opens only after the 100 training epochs and the test evaluation have completed.
- Ensure that an interactive Matplotlib backend is available; non-interactive backends such as `Agg` cannot display the window or receive mouse events.
- Clicks are handled only when they fall inside the plot axes.
</details>

<details>
<summary><b>The arm does not reach the selected point</b></summary>

- Targets closer to the base than approximately 141.4 units lie outside the training data, and the predicted angles are clamped to the training ranges. Select a point between approximately 141.4 and 200 units from the origin.
</details>

<details>
<summary><b>The plot title still reads "target unreachable" after a valid selection</b></summary>

- The title set by a rejected target is not reset by later successful moves. Rejected-target markers likewise remain on the plot.
</details>

---

## Repository Structure

```text
Neural-IK-RoboticArmSimulation/
├── forward_kinematics.py   # Link lengths, forward kinematics, and arm drawing/animation
├── dataset.py              # Synthetic dataset generation
├── plot_dataset.py         # Scatter plot of the dataset workspace
├── inverse_model.py        # MLP definition, training, evaluation, and interactive simulation
├── data/
│   └── dataset.csv         # 10,000 generated samples (x, y, theta1, theta2)
├── media/                  # Screenshots and the demonstration video
└── README.md
```

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:6d28d9,50:1e3a8a,100:0b1d3a&height=120&section=footer" width="100%" alt=""/>
