# Diffusion–Sorption PINN

![Python](https://img.shields.io/badge/python-3.13+-3776AB) ![PyTorch](https://img.shields.io/badge/PyTorch-2.16+-EE4C2C) ![License](https://img.shields.io/badge/license-MIT-green)

**How does a contaminant seep into the soil?** A continuous-time physics-informed neural network (PINN) in the style
of Raissi et al. [1], applied to the nonlinear diffusion–sorption equation and compared with PDEBench reference
data [2, 3]. Seminar project, Scientific Machine Learning (B.Sc.).

![Reference vs. PINN, discovery of D](figures/example_discovery.gif)

| | (A) Solution (forward) | (B) Discovery (inverse) |
|---|---|---|
| **Question** | How does the contaminant spread? | How fast does it diffuse in this soil? |
| **Known** | PDE, all parameters, initial and boundary conditions | form of the PDE, scattered measurements of $u$ |
| **Learned** | $u(t,x)$ | $u(t,x)$ and physical parameters |

## Results

Simulation 0, training seed 1234, default settings, one run per row:

| Run | Relative $L_2$ error of $u$ | Learned $D$ (true: $5 \cdot 10^{-4}$) | Error of $D$ |
|---|---|---|---|
| (A) solution | 2.05 % | – | – |
| (B) discovery, no noise | 1.40 % | $5.017 \cdot 10^{-4}$ | 0.33 % |
| (B) discovery, 1 % noise | 1.05 % | $5.037 \cdot 10^{-4}$ | 0.74 % |
| (B) discovery, 5 % noise | 1.17 % | $5.093 \cdot 10^{-4}$ | 1.85 % |

The largest errors occur at $t \approx 0$ near the surface, where initial and boundary value do not match.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and, for the animations, `ffmpeg` (`brew install ffmpeg`).
Simulation 0 is included, so no download is needed. Run everything from the project folder.

```bash
uv sync                                 # install the dependencies

uv run scripts/train_solution.py        # (A), about 1 h
uv run scripts/train_discovery.py       # (B), about 20 min

RESULT=results/solution_sample0_seed1234.npz
uv run scripts/plotting/plot_results.py  $RESULT    # static figure
uv run scripts/plotting/animate.py       $RESULT    # animation of the soil
uv run scripts/plotting/plot_training.py $RESULT    # animation of the training
```

Quick test of the pipeline in one to two minutes (inaccurate; a full run overwrites the result):

```bash
uv run scripts/train_solution.py --n_adam 500 --maxiter 500
```

## Problem

A contaminant, such as nitrate from fertiliser or spilled oil, lies on the ground and seeps down. Two effects compete [7]:

- **Diffusion** spreads it from high to low concentration, i.e. deeper into the ground.
- **Sorption** holds part of it back on the soil grains and slows the front down. The effect is nonlinear: at low
  concentration the soil holds back relatively more (Freundlich isotherm [6]).

**PDE**

```math
\frac{\partial u}{\partial t} = \frac{D}{R(u)}\,\frac{\partial^2 u}{\partial x^2},
\qquad
R(u) = 1 + \frac{1-\phi}{\phi}\,\rho_s\,k_f\,n_f\,u^{\,n_f-1},
\qquad x \in (0, 1),\; t \in (0, 500]
```

**Initial and boundary conditions**

```math
u(0, x) = u_0,
\qquad
\underbrace{u(t, 0) = 1}_{\text{Dirichlet: contaminant at the surface}},
\qquad
\underbrace{u(t, 1) = D\, \partial_x u(t, 1)}_{\text{Robin: outflow at the bottom}}
```

| Symbol | Meaning | Value |
|---|---|---|
| $u(t,x)$ | dissolved contaminant concentration, normalised | – |
| $x$, $t$ | depth, time | $(0, 1)$ m, $(0, 500]$ s |
| $u_0$ | initial concentration, drawn from $[0, 0.2]$ per simulation [4] | $0.1098$ (simulation 0) |
| $D$ | effective diffusion coefficient | $5 \cdot 10^{-4}$ m²/s |
| $R(u)$ | retardation factor, e.g. $R(0.5) \approx 3.3$: about three times slower | – |
| $\phi$ | porosity | $0.29$ |
| $\rho_s$ | bulk density | $2880$ kg/m³ |
| $k_f$ | Freundlich coefficient | $3.5 \cdot 10^{-4} ~ (\mathrm{m^3/kg})^{n_f}$ |
| $n_f$ | Freundlich exponent | $0.874$ |

At $t = 0$ the initial value $u_0$ contradicts the boundary values (1 at the top, about 0 at the bottom). This is
intended: the contaminant appears suddenly. The steep gradients in these two corners are the hardest part for the PINN.

<details>
<summary><b>Notes on the bottom boundary and on small u</b></summary>

- Because $D$ is small, the Robin condition means $u(t,1) \approx 0$: the contaminant drains out and a thin boundary
  layer forms.
- The PDEBench paper [2] writes $u = D \partial_x u$, while the generator [4] sets the ghost cell to
  $D (u_{N-1} - u_N)/\Delta x \approx -D \partial_x u$. Both mean $u(t,1) \approx 0$; the PINN uses the formula of the paper.
- The smaller $u$, the larger $R$, since $u^{n_f - 1} = u^{-0.126}$. The generator evaluates $R$ at $u + 10^{-6}$ to avoid
  a division by zero; the PINN clips $u$ at $10^{-6}$ inside $R$.

</details>

## Method

A fully connected network $u_\theta$ (inputs $x$ and time, output $u$, `tanh`) approximates the solution. Automatic
differentiation provides its derivatives, which are inserted into the PDE. What remains is the **residual** $f$; it is
zero wherever the network satisfies the PDE.

### Residual

The code does not use the PDE as written above, but an equivalent form without a fraction and with time scaled to
$[0, 1]$. With the final time $T = 500$ s:

**1. Start** with the PDE:

```math
u_t = \frac{D}{R(u)}\, u_{xx}
```

**2. Multiply by $R(u)$.** This is allowed because $R(u) \gt 1$, and it avoids dividing by a network output:

```math
R(u)\, u_t = D\, u_{xx}
```

**3. Scale time** with $\hat t = t / T \in [0, 1]$. The chain rule gives

```math
u_t = \frac{\partial u}{\partial \hat t}\, \frac{d \hat t}{d t} = \frac{1}{T}\, u_{\hat t}
```

**4. Insert** step 3 into step 2:

```math
\frac{1}{T}\, R(u)\, u_{\hat t} = D\, u_{xx}
```

**5. Multiply by $T$:**

```math
R(u)\, u_{\hat t} = D\, T\, u_{xx}, \qquad D\, T = 5 \cdot 10^{-4} \cdot 500 = 0.25
```

**6. Move everything to one side** and insert the network. This is `net_f` in `pinn_core.py`:

```math
\boxed{\, f_\theta(\hat t, x) = R(u_\theta)\, \partial_{\hat t} u_\theta - D\, T\, \partial_{xx} u_\theta \,}
```

Both forms have the same solutions, because the new residual is the original one times $T R(u) \gt 0$. The advantage is the
scale: the coefficient is $0.25$ instead of $5 \cdot 10^{-4}$, so the loss terms have a similar size.

### Loss

**(A) Solution:** initial condition + boundary conditions + physics. The reference is used only for evaluation.

```math
\mathcal{L}(\theta) =
\underbrace{\frac{1}{N_0}\sum_{i=1}^{N_0} \big|u_\theta(0, x_0^i) - u_0\big|^2}_{\text{initial}}
+ \underbrace{\frac{1}{N_b}\sum_{i=1}^{N_b} \Big(\big|u_\theta(\hat t_b^i, 0) - 1\big|^2 + \big|u_\theta(\hat t_b^i, 1) - D\,\partial_x u_\theta(\hat t_b^i, 1)\big|^2\Big)}_{\text{boundary}}
+ \underbrace{\frac{1}{N_f}\sum_{i=1}^{N_f} \big|f_\theta(\hat t_f^i, x_f^i)\big|^2}_{\text{physics}}
```

**(B) Discovery:** measurements + physics. The unknown parameters $\lambda$ are trained together with the weights $\theta$.

```math
\mathcal{L}(\theta, \lambda) =
\underbrace{\frac{1}{N_u}\sum_{i=1}^{N_u} \big|u_\theta(\hat t^i, x^i) - u^i\big|^2}_{\text{data}}
+ \underbrace{\frac{1}{N_u}\sum_{i=1}^{N_u} \big|f_{\theta,\lambda}(\hat t^i, x^i)\big|^2}_{\text{physics}}
```

| | (A) Solution | (B) Discovery |
|---|---|---|
| Points with known $u$ | $N_0 = 100$ initial, $N_b = 100$ per boundary | $N_u = 2000$ random points of the reference |
| Collocation points | $N_f = 10000$ (Latin hypercube) + the 300 points above | the same 2000 points |
| Network | 5 hidden layers × 50 neurons | same |
| Optimiser | 5000 × Adam, then L-BFGS-B | same |
| Example in [1] | Sec. 3.1 Schrödinger, App. A.1 Burgers | Sec. 4.1 Navier–Stokes, App. B.1 Burgers |

### Learnable parameters

| `--learn` | Learned | Difficulty |
|---|---|---|
| `D` (default) | $D$ | easiest |
| `D_kf` | $D$, $k_f$ (strength of the sorption) | weakly identifiable |
| `D_kf_nf` | $D$, $k_f$, $n_f$ (also the shape of the nonlinearity) | hardest |

All other parameters stay at their true value. $D$ and $k_f$ are learned as logarithms, which keeps them positive and
well scaled. Only `D` has been trained in full so far.

<details>
<summary><b>Why D and k_f are hard to separate</b></summary>

The equation only sees $D / R(u)$ with $R(u) = 1 + 2.16 u^{-0.126}$ (true values). The second term dominates
($R \approx 3$ to $7$), so scaling $D$ and $k_f$ by the same factor changes $D/R$ only a little. Expect `D_kf` and `D_kf_nf` to
need clean data, more points and longer training.

Learning $R(u)$ from data with a physics-aware network is the problem studied by authors of the dataset in the
FINN paper [5].

</details>

## Usage

### Options

`--help` lists all options of a script.

| Option | Default | Meaning |
|---|---|---|
| `--sample` | 0 | which PDEBench simulation is the reference (0…9999, they differ in $u_0$) |
| `--seed` | 1234 | training seed: initial weights and sampled points |
| `--depth`, `--width` | 5, 50 | hidden layers, neurons per layer |
| `--n_adam`, `--maxiter` | 5000, 50000 | maximum iterations of Adam and L-BFGS-B |
| `--n_initial`, `--n_boundary`, `--n_collocation` | 100, 100, 10000 | (A) $N_0$, $N_b$, $N_f$ |
| `--n_data` | 2000 | (B) $N_u$ |
| `--learn` | `D` | (B) learned parameters, see above |
| `--noise` | 0 | (B) noise on the measurements, `0.01` = 1 % of their standard deviation |
| `--live` | off | live window; also stores the error curve and elapsed time in the result |
| `--live_every` | 100 | refresh interval of the live window in iterations |
| `--live_close` | off | close the live window automatically at the end |

**Ctrl-C** ends the current phase (Adam or L-BFGS-B) early; the result is still saved.

### Output

`<name>` is `solution_sample{S}_seed{R}` or `discovery_sample{S}_seed{R}_{learn}_noise{N}`. A run with the same values
overwrites the old result.

| Script | Output | Content |
|---|---|---|
| `train_*.py` | `results/<name>.npz` | reference, prediction, training points, loss history, learned parameters |
| `plot_results.py` | `figures/<name>.png` | heatmap, profiles, loss, error over time, learned vs. true parameters |
| `animate.py` | `figures/<name>.mp4`, `.gif` | the **trained** network over the simulation time $t$ |
| `plot_training.py` | `figures/<name>_training.mp4`, `.gif` | the **training** over the iterations (replay of the live window) |

Both animation scripts accept `--format` (`mp4`, `gif` or `both`), `--fps` and `--dpi`.

<details>
<summary><b>Reading the animations and the live window</b></summary>

- **Soil animation:** reference and PINN as soil columns, signed error PINN − reference (red: too high, blue: too low),
  profile $u(x)$ and relative $L_2$ error at each simulation time.
- **Error colour scale:** 99th percentile of the absolute error without $t = 0$; larger values are clipped. Otherwise the
  few large errors in the corners at $t = 0$ would wash out every other frame.
- **Live window:** loss terms, relative $L_2$ error and, for (B), learned / true value of each parameter. The reference is
  used only for this display, never in the loss. Close the window to exit.
- **Without `--live`** the training animation has an empty error panel and shows only the total training time.
- **Without a GUI** (`MPLBACKEND=Agg`) `--live` opens no window but still records the error curve.

</details>

<details>
<summary><b>Run time and tuning</b></summary>

- Full runs on a CPU took about 60 min for (A) and 18 to 20 min for (B). One evaluation of loss and gradient takes about
  70 ms and 17 ms.
- L-BFGS-B stops after at most 50,000 function evaluations (`maxfun`), as in the original code.
- If the physics loss stays large, try more Adam iterations, more collocation points, or denser points near $t = 0$ and
  $x = 0$.

</details>

## Data

| Dataset | PDEBench, `1D/diffusion-sorption` [3], license CC BY 4.0 |
|---|---|
| Included | `data/diff_sorp_sample0.npz` (0.8 MB): simulation 0 with `x`, `t`, `u` and all parameters |
| Full file | `data/1D_diff-sorp_NA_NA.h5` (4.2 GB, not in git): 10,000 simulations with different $u_0$ |
| Grid | 1024 cells in $x$, 101 time steps (every 5 s) |

![Reference solution](figures/diff_sorp_sample0.png)

The full file is needed only for other simulations. They are extracted automatically when `--sample` is set.

```bash
curl -L -o data/1D_diff-sorp_NA_NA.h5 https://darus.uni-stuttgart.de/api/access/datafile/133020
md5 data/1D_diff-sorp_NA_NA.h5                  # expect 9d466d1213065619d087319e16d9a938

uv run scripts/inspect_dataset.py               # structure and summary of the file
uv run scripts/extract_sample.py --index 1      # extract and plot one simulation
uv run scripts/plotting/plot_3d.py --index 1    # 3D surface (--show: rotatable, --elev / --azim: camera)
```

<details>
<summary><b>3D view</b></summary>

Black lines: profiles at $t$ = 0, 50, 125, 250 and 500 s.

![Reference solution, 3D](figures/diff_sorp_sample0_3d.png)

</details>

<details>
<summary><b>File layout, generation and checks</b></summary>

One HDF5 group per simulation, `0000` to `9999`:

| Key | Shape | Description |
|---|---|---|
| `<id>/data` | `(101, 1024, 1)` | $u(t, x)$ |
| `<id>/grid/x` | `(1024,)` | cell centres in $(0, 1)$ |
| `<id>/grid/t` | `(101,)` | 0, 5, …, 500 s |
| attribute `config` | – | YAML with all simulation parameters |

**Generation [4]:** finite volumes in space, adaptive explicit Runge–Kutta 4(5) in time (`scipy.integrate.solve_ivp`).

**Checks on the downloaded file:**

- No NaNs, $u \in [0.0005, 0.9996]$, and every time step changes the solution.
- The front reaches 0.59 to 0.68 m at $t = 500$ s in all samples checked, depending on $u_0$.
- The finite-difference residual of the PDE away from the boundary layers ($t \ge 50$ s, $0.05 \lt x \lt 0.9$) is about 4 %
  relative. This is consistent with the coarse 5 s output, so the data satisfy the equation.

</details>

## Project structure

```
├── data/                     simulation 0 (.npz); full PDEBench file (not in git)
├── results/                  one .npz per training run (not in git)
├── figures/                  reference plots, example GIF; figures of runs (not in git)
└── scripts/
    ├── inspect_dataset.py    structure and summary of the HDF5 file
    ├── extract_sample.py     extract one simulation to .npz and plot it
    ├── pinn_core.py          shared PINN class: network, residual, training loop
    ├── train_solution.py     (A) data-driven solution
    ├── train_discovery.py    (B) data-driven discovery
    └── plotting/
        ├── live_plot.py      live window during training
        ├── plot_training.py  animation of the training
        ├── plot_results.py   static figure
        ├── animate.py        animation of the soil cross-section
        └── plot_3d.py        3D surface of a simulation
```

Dependencies are in `pyproject.toml` / `uv.lock`. Format and lint with `uv run ruff format scripts` and
`uv run ruff check scripts`.

## Relation to the original code

The scripts follow the TensorFlow 1 code of [1] ([maziarraissi/PINNs](https://github.com/maziarraissi/PINNs)) as closely
as possible and keep its method names (`net_u`, `net_f`, `neural_net`, …).

| Here | Original |
|---|---|
| `PhysicsInformedNN` (abstract; subclasses implement `loss_terms()`) | `Burgers.py`, `Schrodinger.py` |
| `PINNSolution`, sampling of the points | `Schrodinger.py`; `Burgers.py` (known points are also collocation points) |
| `PINNDiscovery`, log parameters, noise | `Burgers.py` (identification), `NavierStokes.py` |
| Adam, then L-BFGS-B with the same options | `train()` in the same files |

<details>
<summary><b>Deliberate differences</b></summary>

- **PyTorch** instead of TensorFlow 1, which does not run on current Python versions (`tf.gradients` →
  `torch.autograd.grad`, `ScipyOptimizerInterface` → `scipy.optimize.minimize` with identical options).
- **`scipy.stats.qmc`** instead of the unmaintained `pyDOE` for Latin hypercube sampling.
- **float64** instead of float32, because L-BFGS-B is sensitive to round-off at small losses.
- **Scaled time**, see [Residual](#residual). Inputs are also normalised to $[-1, 1]$, as in the original.
- **True domain bounds** $[0,1]^2$ instead of the min/max of the grid, because $x = 0$ and $x = 1$ lie just outside the cell
  centres.
- **Clipped $u$** inside $R(u)$: the network can output small negative values, for which $u^{n_f-1}$ would be NaN.
- **5 × 50 network** instead of the 8 × 20 network of the Burgers example.

</details>

<details>
<summary><b>Names and step numbers in the code</b></summary>

| Here | Original / paper |
|---|---|
| loss terms `initial`, `boundary`, `physics` | $\mathrm{MSE}_0$, $\mathrm{MSE}_b$, $\mathrm{MSE}_f$ |
| loss terms `data`, `physics` | $\mathrm{MSE}_u$, $\mathrm{MSE}_f$ |
| `X_grid`, `u_grid`, `u_ref` | `X_star`, `u_star`, `Exact` |
| `lower_bound`, `upper_bound` | `lb`, `ub` |

| Comment in the code | Stage |
|---|---|
| Step 0.1 – 0.5 | preparation: network, initialisation, normalisation, data and collocation points |
| Step 1 – 10 | one training step (prediction, autodiff, residual, loss, gradient, update) and its repetition |
| Step 11 – 13 | stopping, prediction on the full grid, error against the reference |

</details>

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

<details>
<summary><b>BibTeX</b></summary>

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

</details>
