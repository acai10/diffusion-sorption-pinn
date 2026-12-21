# PINN Example: Diffusion–Sorption ("How a Contaminant Seeps into the Soil")

Working folder for a seminar presentation (Scientific Machine Learning, B.Sc. level).
It contains a worked example of a **continuous-time physics-informed neural network (PINN)**
in the style of Raissi, Perdikaris & Karniadakis (2019) [1]. It covers both tasks of that paper:
**data-driven solution** (forward problem) and **data-driven discovery** (inverse problem:
learning physical parameters). Instead of an equation from that paper, it uses the
**nonlinear diffusion–sorption equation** from groundwater hydrology. The PINN is compared against
reference data from the public **PDEBench** dataset [2, 3].

---

## 1. Everyday picture

A contaminant, such as nitrate from fertiliser or spilled oil, sits on the ground surface. It
**seeps downwards into the soil**. Two effects compete:

- **Diffusion:** the contaminant spreads from high to low concentration, i.e. deeper into the ground.
- **Sorption:** soil grains hold back part of the contaminant at their surface. This **slows the front down**.
  The effect is nonlinear: at *low* concentration the soil holds back *relatively more* than at high
  concentration (Freundlich isotherm [6]).

The result is a **concentration front that moves from the surface into the depth**, see the figure in Sec. 4.

## 2. Problem statement

**PDE (nonlinear):**

```math
\frac{\partial u}{\partial t} = \frac{D}{R(u)}\,\frac{\partial^2 u}{\partial x^2},
\qquad
R(u) = 1 + \frac{1-\phi}{\phi}\,\rho_s\,k_f\,n_f\,u^{\,n_f-1},
\qquad x \in (0, 1),\; t \in (0, 500]
```

| Symbol | Meaning | Value in the data |
|---|---|---|
| $u(t,x)$ | contaminant concentration (dissolved), normalised | – |
| $x$ | depth below the surface | $(0, 1)$ m |
| $t$ | time | $(0, 500]$ s |
| $D$ | effective diffusion coefficient | $5 \cdot 10^{-4}$ m²/s |
| $R(u)$ | retardation factor: how strongly the soil slows the contaminant down (**nonlinear in $u$**) | – |
| $\phi$ | porosity of the soil | $0.29$ |
| $\rho_s$ | bulk density of the soil | $2880$ kg/m³ |
| $k_f$ | Freundlich coefficient | $3.5 \cdot 10^{-4}$ (m³/kg)$^{n_f}$ |
| $n_f$ | Freundlich exponent | $0.874$ |

For example, $R(0.5) \approx 3.3$: the contaminant spreads about three times slower than without sorption.
The nonlinearity enters through $u^{ n_f - 1} = u^{-0.126}$. The smaller $u$ is, the larger $R$ becomes.
(The generator evaluates $R$ at $u + 10^{-6}$ to avoid division by zero [4].)

**Initial condition (constant):**

```math
u(0, x) = u_0
```

The soil starts clean or slightly contaminated. Each simulation draws $u_0$ uniformly from $[0, 0.2]$ [4].
In the chosen sample, $u_0 = 0.1098$.

**Boundary conditions (two different types):**

```math
\underbrace{u(t, 0) = 1}_{\text{Dirichlet: contaminant permanently at the surface}}
\qquad
\underbrace{u(t, 1) = D\, \partial_x u(t, 1)}_{\text{Robin: outflow at the bottom}}
```

Because $D$ is small, the Robin condition in practice means $u(t,1) \approx 0$. The contaminant drains out
at the bottom, and a thin boundary layer forms there.
(The PDEBench paper [2] writes $u = D \partial_x u$, while the generator code [4] sets the ghost cell to
$D (u_{N-1} - u_N)/\Delta x \approx -D \partial_x u$. With $D = 5\cdot 10^{-4}$ both mean $u(t,1) \approx 0$; the PINN uses
the formula from the paper.)

**Note:** at $t=0$ the initial value $u_0$ and the boundary values ($1$ at the top, $\approx 0$ at the bottom)
disagree. That is physically intended: the contaminant appears "suddenly" at the surface. It produces steep
gradients near the two corners $t \approx 0$, which are the hardest regions for the PINN.

## 3. PINN formulation

A fully connected network $u_\theta(t, x)$ (inputs `t, x`, output `u`, `tanh` activations)
approximates the solution. Automatic differentiation provides $u_t$, $u_x$ and $u_{xx}$ and
hence the **residual**:

```math
f_\theta(t, x) := \partial_t u_\theta - \frac{D}{R(u_\theta)}\, \partial_{xx} u_\theta
```

**Practical hint:** normalise the inputs, e.g. $\hat t = t / 500 \in [0,1]$. In normalised time the
coefficient becomes $500 \cdot D = 0.25$, which keeps the loss terms on a similar scale.
Multiplying the residual by $R(u_\theta)$, i.e. using $R(u_\theta) u_t - D u_{xx}$, avoids dividing by $R$.

The same data set supports both problem classes of [1]. They differ only in **what is known**
and **what is learned**:

| | (A) Data-driven **solution** (forward) | (B) Data-driven **discovery** (inverse) |
|---|---|---|
| Paper analogue | Sec. 3.1, Schrödinger / Burgers (App. A.1) | Sec. 4.1, Navier–Stokes / Burgers (App. B.1) |
| Known | PDE including all parameters; initial + boundary conditions | PDE *form*; scattered measurements of $u$ |
| Unknown / learned | $u(t,x)$ on the whole domain | $u(t,x)$ **and** physical parameters |
| Training data | `N_0` initial points, `N_b` boundary points (top and bottom) | `N_u` random points $(t^i, x^i, u^i)$ from the interior |
| Ground truth for evaluation | full reference field `u` | `u` and the true parameter values (table above) |

### (A) Data-driven solution

The network knows the PDE including all parameters. It sees **only** the initial and boundary conditions
and must predict $u$ everywhere. Loss function:

```math
\mathcal{L}(\theta) =
\underbrace{\frac{1}{N_0}\sum_{i=1}^{N_0} \big|u_\theta(0, x_0^i) - u_0\big|^2}_{\text{initial condition}}
+ \underbrace{\frac{1}{N_b}\sum_{i=1}^{N_b} \Big(\big|u_\theta(t_b^i, 0) - 1\big|^2 + \big|u_\theta(t_b^i, 1) - D\,\partial_x u_\theta(t_b^i, 1)\big|^2\Big)}_{\text{Dirichlet (top) + Robin (bottom)}}
+ \underbrace{\frac{1}{N_f}\sum_{i=1}^{N_f} \big|f_\theta(t_f^i, x_f^i)\big|^2}_{\text{physics (collocation points)}}
```

Suggested starting point, by analogy with [1]: `N_0 ≈ 100`, `N_b ≈ 100` per boundary,
`N_f ≈ 10,000` (Latin Hypercube Sampling, possibly denser near $t = 0$ and $x = 0$),
4–5 hidden layers × 50–100 neurons, Adam followed by L-BFGS.
**The reference solution is used only for evaluation** (relative $L^2$ error), never for training.

### (B) Data-driven discovery

Now physical parameters are unknown. In the everyday picture: *"We took soil samples at a few depths and
times. How fast does the contaminant spread, and how strongly does this soil hold it back?"*
They become **trainable parameters** next to the network weights. Loss function:

```math
\mathcal{L}(\theta, \lambda) = \frac{1}{N_u}\sum_{i=1}^{N_u} \big|u_\theta(t^i, x^i) - u^i\big|^2
+ \frac{1}{N_f}\sum_{i=1}^{N_f} \big|f_{\theta,\lambda}(t_f^i, x_f^i)\big|^2
```

Possible variants, from easy to hard:

1. **Learn $D$** (all other parameters known). Target: $D = 5\cdot 10^{-4}$.
2. **Learn $D$ and the sorption strength** $k_f$. Targets: $5\cdot 10^{-4}$ and $3.5\cdot 10^{-4}$.
3. **Learn $D$, $k_f$ and $n_f$**, i.e. also the "shape" of the nonlinearity. Target $n_f = 0.874$.
   For the presentation this tells the strongest "discovery" story, but it is the hardest to identify.

Suggested starting point, as in [1, Sec. 4.1]: `N_u ≈ 2,000` random points from the reference field,
plus an experiment with 1 % noise. Report the relative error of each learned parameter.
Learn the parameters in log space, e.g. $D = e^{\lambda_1}$, so they stay positive and well-scaled.

*Background:* learning the retardation factor $R(u)$ from data with a physics-aware network is exactly
the problem studied by the dataset's authors in the "Finite Volume Neural Network" (FINN) paper [5].

## 4. Data

| | |
|---|---|
| Dataset | PDEBench Datasets, `1D/diffusion-sorption` [3] |
| File | `data/1D_diff-sorp_NA_NA.h5` (≈ 4.2 GB, **not** meant for version control) |
| Download | <https://darus.uni-stuttgart.de/api/access/datafile/133020> |
| MD5 | `9d466d1213065619d087319e16d9a938` (verified after download) |
| License | CC BY 4.0 (attribution required, see Sources) |
| Content | 10,000 simulations; they differ only in the initial value $u_0 \sim \mathcal{U}[0, 0.2]$ |

HDF5 layout: one group per simulation, `"0000"` … `"9999"`:

| Key | Shape | Description |
|---|---|---|
| `<id>/data` | `(101, 1024, 1)` | $u(t, x)$ |
| `<id>/grid/x` | `(1024,)` | cell centres in $(0, 1)$ |
| `<id>/grid/t` | `(101,)` | $0, 5, 10, \dots, 500$ s |
| attribute `config` | – | YAML with all simulation parameters |

How the data was generated [4]: finite-volume discretisation in space (1024 cells), time integration with
an adaptive explicit Runge–Kutta 4(5) method (`scipy.integrate.solve_ivp`), output every 5 s.

**Extracted sample:** `data/diff_sorp_sample0.npz` holds simulation `0000` (`x`, `t`, `u` and all
parameters). It is small (≈ 0.8 MB) and is the file the PINN code should load.

![Reference solution](figures/diff_sorp_sample0.png)

The same solution as a 3D surface (black lines: profiles at t = 0, 50, 125, 250, 500 s):

![Reference solution, 3D](figures/diff_sorp_sample0_3d.png)

### Checks on the downloaded file

- No NaNs, $u \in [0.0005, 0.9996]$, and every time step changes the solution (no frozen tail).
- The front reaches a depth of about 0.6 m at $t = 500$ s. This holds for all samples checked
  (between 0.59 and 0.68 m, depending on $u_0$).
- A finite-difference PDE residual, evaluated on the stored grid away from the boundary layers
  ($t \ge 50$ s, $0.05 < x < 0.9$), is about 4 % relative. That is consistent with the coarse 5 s output interval,
  so the data satisfy the equation.

## 5. Folder structure

```
diffusion_sorption_pinn/
├── README.md                    this file
├── LICENSE                      MIT license (code only, see "License")
├── pyproject.toml, uv.lock      Python dependencies (managed with uv)
├── data/
│   ├── 1D_diff-sorp_NA_NA.h5    full PDEBench file (4.2 GB)
│   └── diff_sorp_sample0.npz    one extracted simulation (created on demand for other samples)
├── results/                     written by the training scripts (one .npz per run; not in git)
├── figures/                     reference plots; figures and animations of runs (not in git)
└── scripts/
    ├── inspect_dataset.py       print the HDF5 structure and a summary of the samples
    ├── extract_sample.py        extract one simulation to .npz and plot it
    ├── pinn_core.py             shared PINN class (network, residual, Adam + L-BFGS-B loop with tqdm)
    ├── train_solution.py        (A) data-driven solution
    ├── train_discovery.py       (B) data-driven discovery
    └── plotting/
        ├── live_plot.py         live window during training (--live): loss, error, learned parameters
        ├── plot_training.py     MP4 + GIF of the training (the live window replayed from a result file)
        ├── plot_results.py      static figure: heatmap, slices, loss, L2 error over t, parameter error
        ├── animate.py           MP4 + GIF: soil cross-section, reference vs. PINN, error over time
        └── plot_3d.py           3D surface plot of an extracted sample
```

`results/` and the figures/animations built from them (`figures/*_seed*`) are listed in `.gitignore`;
they can be rebuilt at any time with the scripts below. Only the two reference plots of the data are versioned.

## 6. Usage

Dependencies are managed with [uv](https://docs.astral.sh/uv/) (`torch`, `scipy`, `tqdm`, `numpy`, `h5py`,
`matplotlib`). The MP4 and GIF export needs `ffmpeg` (`brew install ffmpeg`).

```bash
cd diffusion_sorption_pinn
uv sync                                       # create .venv from pyproject.toml / uv.lock

# re-download the data if needed (≈ 4.2 GB)
curl -L -o data/1D_diff-sorp_NA_NA.h5 https://darus.uni-stuttgart.de/api/access/datafile/133020
md5 data/1D_diff-sorp_NA_NA.h5                # expect 9d466d1213065619d087319e16d9a938

uv run scripts/inspect_dataset.py data/1D_diff-sorp_NA_NA.h5
uv run scripts/extract_sample.py --index 0    # another simulation: --index N
uv run scripts/plotting/plot_3d.py --index 0  # 3D surface; --show opens a rotatable window,
                                              # --elev / --azim change the camera angle
```

### Training, plots and animation

All commands are run from the project folder (`cd diffusion_sorption_pinn`). The defaults are
`--sample 0 --seed 1234`, and for (B) additionally `--learn D --noise 0`.

```bash
# (A) data-driven solution (forward problem)
uv run scripts/train_solution.py
#   -> results/solution_sample0_seed1234.npz

# (B) data-driven discovery (inverse problem); --learn D | D_kf | D_kf_nf, --noise 0.01 for 1 % noise
uv run scripts/train_discovery.py
#   -> results/discovery_sample0_seed1234_D_noise0.npz

# figures and animations from any result file (--format mp4|gif|both for the animations)
uv run scripts/plotting/plot_results.py  results/solution_sample0_seed1234.npz   # -> figures/solution_sample0_seed1234.png
uv run scripts/plotting/animate.py       results/solution_sample0_seed1234.npz   # -> figures/solution_sample0_seed1234.mp4 / .gif
uv run scripts/plotting/plot_training.py results/solution_sample0_seed1234.npz   # -> figures/solution_sample0_seed1234_training.mp4 / .gif

# all options
uv run scripts/train_solution.py --help
```

**Quick test first:** a full run of (A) can take up to about an hour (see run time below). A short run checks
the whole pipeline in one to two minutes. The result is inaccurate, and the full run later overwrites the file:

```bash
uv run scripts/train_solution.py --n_adam 500 --maxiter 500
uv run scripts/plotting/animate.py results/solution_sample0_seed1234.npz
```

Result file names: `solution_sample{S}_seed{R}.npz` and `discovery_sample{S}_seed{R}_{learn}_noise{N}.npz`.
Each file contains the reference, the prediction on the full grid, the training points, the loss history,
the learned parameters for (B) and, for runs with `--live`, the error curve over the iterations.

Progress is shown with `tqdm` (Adam phase, then L-BFGS-B phase). **Ctrl-C** stops the current phase and
keeps the current weights, so a long L-BFGS-B run can be cut short and the result is still saved.
Useful options: `--n_adam` (default 5000), `--maxiter` (L-BFGS-B, default 50000, as in the repo),
`--depth` / `--width` (default 5 × 50), and `--n_initial --n_boundary --n_collocation` (A, paper: $N_0, N_b, N_f$)
or `--n_data` (B, paper: $N_u$).

**Live monitor.** With `--live` a window opens during training and shows the loss terms, the relative $L_2$ error
against the reference solution and, for (B), the relative error of every learned parameter in % (legend: learned and true value); the title shows the
elapsed training time. It is refreshed every
`--live_every` iterations (default 100); close the window at the end to exit, or add `--live_close` to close it
automatically (useful when several runs are started one after another). The reference is used only for this
display, never in the loss. The error curve and the elapsed time are stored in the result file, and
`plotting/plot_training.py` replays the whole training as MP4 + GIF. For runs without `--live` the error panel of that
animation stays empty and the title shows only the total training time. Without a GUI
(e.g. `MPLBACKEND=Agg`) `--live` opens no window but still records the error curve.

```bash
uv run scripts/train_solution.py --live
uv run scripts/train_discovery.py --live --live_every 50
```

**Names in the code vs. the paper.** The loss terms are called `initial`, `boundary`, `physics` (A) and `data`,
`physics` (B), i.e. $\mathrm{MSE}_0, \mathrm{MSE}_b, \mathrm{MSE}_f$ and $\mathrm{MSE}_u, \mathrm{MSE}_f$ in the paper.
The repo's `X_star`, `u_star`, `Exact`, `lb`, `ub` are `X_grid`, `u_grid`, `u_ref`, `lower_bound`, `upper_bound` here;
method names (`net_u`, `net_f`, `neural_net`, …) are kept from the repo.

**Two kinds of seeds.** `--sample` selects *which simulation* of the data set is the reference (0…9999; they
differ in the initial value $u_0$). `--seed` is the *training seed* (weight initialisation and sampling of the
points). Both are part of the result file name, so runs with a different sample or seed do not overwrite each other
(a run with the same values does). The plotting scripts need no changes: they only read the result file.
A sample that has not been extracted yet is read from the HDF5 file automatically.

**Code style.** The code is formatted and linted with [ruff](https://docs.astral.sh/ruff/) (dev dependency,
settings in `pyproject.toml`): `uv run ruff format scripts` and `uv run ruff check scripts`.

**Animation.** `plotting/animate.py` works for both problems and writes an MP4 and a GIF (`--format` selects one of them).
Panels: reference and PINN prediction as soil columns, the signed error PINN − reference (red: PINN too high,
blue: too low), the current profile $u(x)$ and the relative $L_2$ error of the trained PINN at each simulation time $t$, with a marker
at the current time. All panels show the final, trained network; the training progress over the iterations is in
the training animation (`plotting/plot_training.py`) and in the bottom row of the static figure.
The error colour scale is the 99th percentile of |error| without $t = 0$: there, initial and surface value do not
match, and the few large errors at that corner would otherwise wash out every later frame. Larger values are clipped.

### How the scripts map to the repo

| Here | Original code in the PINNs repo |
|---|---|
| abstract base class `PhysicsInformedNN` in `pinn_core.py` (`initialize_NN`, `xavier_init`, `neural_net`, `net_u`, `net_f`, `train`, `predict`); subclasses implement `loss_terms()` | `Burgers.py` (appendix), `Schrodinger.py` (main) |
| `PINNSolution`, sampling of $N_0$, $N_b$, $N_f$ points | `Schrodinger.py` (initial and boundary sampling), `Burgers.py` (data points are also collocation points) |
| `PINNDiscovery`, trainable $\lambda$ in log space, noise recipe | `continuous_time_identification (Burgers)/Burgers.py`, `NavierStokes.py` |
| Adam, then L-BFGS-B with the original options (`maxiter`, `maxfun`, `maxcor`, `maxls`, `ftol`) | `train()` in the same files |

The comments "Step 0.1 … Step 13" in the code mark the stages of the training loop:
Steps 0.1–0.5 = preparation (network, initialisation, input normalisation, data and collocation points),
Steps 1–10 = one training step (prediction, autodiff, residual, loss, gradient, update) and its repetition,
Steps 11–13 = stopping, prediction on the full grid and error against the reference.

**Deliberate differences to the original (TensorFlow 1) code:**

- PyTorch instead of TensorFlow 1 (`tf.gradients` → `torch.autograd.grad`; `ScipyOptimizerInterface` → `scipy.optimize.minimize`
  with identical options). The original does not run on current Python versions.
- Latin hypercube sampling with `scipy.stats.qmc` instead of `pyDOE` (unmaintained).
- float64 instead of float32, because L-BFGS-B is sensitive to round-off once the loss gets small.
- Time is rescaled to $\hat t = t/500$, so the PDE reads $R(u) u_{\hat t} = 0.25 u_{xx}$, which keeps the loss terms
  on a similar scale (hint in Sec. 3). Network inputs are additionally normalised to $[-1, 1]$ as in the repo.
- The domain bounds are the true bounds $[0,1]^2$ instead of the min/max of the data grid, because the boundary points
  $x = 0$ and $x = 1$ lie slightly outside the cell centres of the grid.
- $u$ is clipped at $10^{-6}$ inside $R(u)$ (the network can output small negative values, and $u^{n_f-1}$ would be NaN).
- Defaults follow Sec. 3 (5 hidden layers × 50 neurons) rather than the 8 × 20 network of the Burgers example.

**Run time** (CPU, float64, default settings): one loss + gradient evaluation takes about 70 ms for (A) and 17 ms
for (B). Measured full runs (5,000 Adam iterations, then L-BFGS-B until `maxfun` = 50,000 function evaluations, as in
the repo): **about 62 min for (A) and 18 min for (B)**. Ctrl-C ends a phase early.

**Identifiability in (B):** with $D$ and $k_f$ both unknown, the equation only sees $D / R(u)$ with
$R(u) = 1 + 2.16 u^{-0.126}$ (true values). Since the second term dominates ($R \approx 3$–$7$), scaling $D$ and $k_f$
by the same factor changes $D/R$ only a little. The two parameters are therefore only weakly identifiable: expect
`--learn D` to work best, `D_kf` and `D_kf_nf` to need clean data, more points and longer training.

**Results of the first full runs** (sample 0, seed 1234, default settings):

| Run | Relative $L_2$ error of $u$ | Learned parameter |
|---|---|---|
| (A) solution | 2.05 % | – |
| (B) discovery of $D$, no noise | 1.40 % | $D = 5.017 \cdot 10^{-4}$ (error 0.33 %) |
| (B) discovery of $D$, 1 % noise | 1.05 % | $D = 5.037 \cdot 10^{-4}$ (error 0.74 %) |

The largest errors occur near $t \approx 0$ at the surface, where initial and boundary value do not match.
If $\mathrm{MSE}_f$ stays large in other settings, try more Adam iterations, more collocation points, or denser
collocation points near $t = 0$ and $x = 0$.

## License

The code in this repository is released under the [MIT License](LICENSE).
The data are **not** covered by it: `data/diff_sorp_sample0.npz` is an excerpt of the PDEBench Datasets [3],
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cite [2, 3] when using them.

## Sources

[1] M. Raissi, P. Perdikaris, G. E. Karniadakis. *Physics-informed neural networks: A deep learning
framework for solving forward and inverse problems involving nonlinear partial differential equations.*
Journal of Computational Physics 378 (2019) 686–707. <https://doi.org/10.1016/j.jcp.2018.10.045>

[2] M. Takamoto, T. Praditia, R. Leiteritz, D. MacKinlay, F. Alesiani, D. Pflüger, M. Niepert.
*PDEBench: An Extensive Benchmark for Scientific Machine Learning.* Advances in Neural Information
Processing Systems 35 (NeurIPS 2022), Datasets and Benchmarks Track. <https://arxiv.org/abs/2210.07182>

[3] M. Takamoto, T. Praditia, R. Leiteritz, D. MacKinlay, F. Alesiani, D. Pflüger, M. Niepert.
*PDEBench Datasets.* DaRUS, University of Stuttgart, 2022 (Version 8, 2024). CC BY 4.0.
<https://doi.org/10.18419/darus-2986>

[4] PDEBench code repository: data generator `pdebench/data_gen/src/sim_diff_sorp.py`,
`pdebench/data_gen/gen_diff_sorp.py` and configuration `pdebench/data_gen/configs/diff-sorp.yaml`.
<https://github.com/pdebench/PDEBench>

[5] T. Praditia, M. Karlbauer, S. Otte, S. Oladyshkin, M. V. Butz, W. Nowak.
*Finite Volume Neural Network: Modeling Subsurface Contaminant Transport.*
ICLR 2021 Workshop on Deep Learning for Simulation (SimDL). <https://arxiv.org/abs/2104.06010>

[6] H. Freundlich. *Über die Adsorption in Lösungen.* Zeitschrift für Physikalische Chemie 57 (1907) 385–470.
<https://doi.org/10.1515/zpch-1907-5723>

[7] J. Bear. *Dynamics of Fluids in Porous Media.* American Elsevier, New York, 1972 (reprinted by Dover, 1988).
Standard reference for transport in porous media.

### BibTeX

```bibtex
@article{raissi2019pinn,
  title   = {Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations},
  author  = {Raissi, Maziar and Perdikaris, Paris and Karniadakis, George E.},
  journal = {Journal of Computational Physics},
  volume  = {378},
  pages   = {686--707},
  year    = {2019},
  doi     = {10.1016/j.jcp.2018.10.045}
}

@inproceedings{takamoto2022pdebench,
  title     = {{PDEBench}: An Extensive Benchmark for Scientific Machine Learning},
  author    = {Takamoto, Makoto and Praditia, Timothy and Leiteritz, Raphael and MacKinlay, Dan and Alesiani, Francesco and Pfl{\"u}ger, Dirk and Niepert, Mathias},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS), Datasets and Benchmarks Track},
  volume    = {35},
  year      = {2022},
  url       = {https://arxiv.org/abs/2210.07182}
}

@data{darus-2986_2022,
  author    = {Takamoto, Makoto and Praditia, Timothy and Leiteritz, Raphael and MacKinlay, Dan and Alesiani, Francesco and Pfl{\"u}ger, Dirk and Niepert, Mathias},
  publisher = {DaRUS},
  title     = {{PDEBench Datasets}},
  year      = {2022},
  doi       = {10.18419/darus-2986},
  url       = {https://doi.org/10.18419/darus-2986}
}

@inproceedings{praditia2021finn,
  title     = {Finite Volume Neural Network: Modeling Subsurface Contaminant Transport},
  author    = {Praditia, Timothy and Karlbauer, Matthias and Otte, Sebastian and Oladyshkin, Sergey and Butz, Martin V. and Nowak, Wolfgang},
  booktitle = {ICLR 2021 Workshop on Deep Learning for Simulation (SimDL)},
  year      = {2021},
  url       = {https://arxiv.org/abs/2104.06010}
}

@article{freundlich1907adsorption,
  title   = {{\"U}ber die Adsorption in L{\"o}sungen},
  author  = {Freundlich, Herbert},
  journal = {Zeitschrift f{\"u}r Physikalische Chemie},
  volume  = {57},
  pages   = {385--470},
  year    = {1907},
  doi     = {10.1515/zpch-1907-5723}
}

@book{bear1972dynamics,
  title     = {Dynamics of Fluids in Porous Media},
  author    = {Bear, Jacob},
  publisher = {American Elsevier},
  address   = {New York},
  year      = {1972}
}
```
