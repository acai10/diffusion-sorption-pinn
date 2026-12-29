"""Shared building blocks for the diffusion-sorption PINNs (continuous time).

The structure follows the reference implementations of Raissi et al.
(https://github.com/maziarraissi/PINNs), in particular
    appendix/continuous_time_inference (Burgers)/Burgers.py
    appendix/continuous_time_identification (Burgers)/Burgers.py
    main/continuous_time_inference (Schrodinger)/Schrodinger.py
i.e. a class `PhysicsInformedNN` with `initialize_NN`, `xavier_init`, `neural_net`,
`net_u`, `net_f`, `train` and `predict`, trained with Adam followed by L-BFGS-B
(same L-BFGS-B options as `ScipyOptimizerInterface` in the original code).

Deliberate differences to the original (TensorFlow 1) code:
  * PyTorch instead of TensorFlow 1: `tf.gradients` -> `torch.autograd.grad`,
    `ScipyOptimizerInterface` -> `scipy.optimize.minimize` with the same options.
  * Latin hypercube sampling with `scipy.stats.qmc` instead of `pyDOE` (unmaintained).
  * float64 instead of float32: L-BFGS-B is sensitive to round-off once the loss is small.
  * Time is rescaled to t_hat = t / T in [0, 1]. The equation then reads
        R(u) * u_t_hat - (D * T) * u_xx = 0,   with D * T = 0.25,
    which keeps the loss terms on a similar scale (see README, "Residual").
  * u is clipped at 1e-6 inside R(u): the network may return small negative values,
    and (negative)^(n_f - 1) would be NaN.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import torch
from extract_sample import save_sample
from scipy.optimize import minimize
from scipy.stats import qmc
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
DTYPE = torch.float64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    """Seed numpy and torch (the repo examples call np.random.seed / tf.set_random_seed)."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_tensor(a) -> torch.Tensor:
    return torch.as_tensor(a, dtype=DTYPE, device=DEVICE)


def lhs(n_dim: int, n_samples: int) -> np.ndarray:
    """Latin hypercube sample in [0, 1]^n_dim, drop-in for `pyDOE.lhs` (seeded via numpy)."""
    return qmc.LatinHypercube(d=n_dim, seed=np.random.randint(0, 2**31 - 1)).random(n_samples)


def gradients(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Counterpart of `tf.gradients(y, x)[0]`; create_graph=True allows higher derivatives."""
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y), create_graph=True)[0]


def add_common_args(parser) -> None:
    """Command line options shared by the solution and the discovery script."""
    parser.add_argument(
        "--sample", type=int, default=0, help="index of the PDEBench simulation (= dataset seed, 0..9999)"
    )
    parser.add_argument(
        "--seed", type=int, default=1234, help="training seed: weight initialisation and point sampling"
    )
    parser.add_argument("--depth", type=int, default=5, help="number of hidden layers")
    parser.add_argument("--width", type=int, default=50, help="neurons per hidden layer")
    parser.add_argument("--n_adam", type=int, default=5000, help="Adam iterations")
    parser.add_argument("--maxiter", type=int, default=50000, help="max. L-BFGS-B iterations")
    parser.add_argument(
        "--live", action="store_true", help="show a live window with loss and error during training (live_plot.py)"
    )
    parser.add_argument(
        "--live_every", type=int, default=100, help="refresh interval of the live window in iterations (multiple of 10)"
    )
    parser.add_argument(
        "--live_close",
        action="store_true",
        help="close the live window automatically when training is done (batch runs)",
    )


def load_sample(index: int) -> dict:
    """Load data/diff_sorp_sample{index}.npz; extract it from the big HDF5 file if missing."""
    path = ROOT / f"data/diff_sorp_sample{index}.npz"
    if not path.exists():
        save_sample(index)
    data = np.load(path)
    return {k: data[k] for k in data.files}


def load_problem(sample: int) -> dict:
    """Load one reference simulation and prepare grids the same way the repo examples do."""
    data = load_sample(sample)
    t_end = float(data["t"][-1])  # final time in seconds (500)
    t_hat = data["t"].flatten()[:, None] / t_end  # normalised time t_hat = t / t_end in [0, 1]
    x = data["x"].flatten()[:, None]  # depth in m
    u_ref = data["u"]  # reference solution, shape (n_t, n_x) ("Exact" in the repo)

    # Full space-time grid as a list of points and the reference values on it
    # ("X_star" and "u_star" in the repo).
    X_mesh, T_mesh = np.meshgrid(x, t_hat)
    X_grid = np.hstack((X_mesh.flatten()[:, None], T_mesh.flatten()[:, None]))  # columns: x, t_hat
    u_grid = u_ref.flatten()[:, None]

    # Domain bounds ("lb", "ub" in the repo). Fixed to the true domain instead of the min/max of the
    # grid, because the boundary points x = 0 and x = 1 lie slightly outside the cell centres.
    lower_bound = np.array([0.0, 0.0])
    upper_bound = np.array([1.0, 1.0])

    physical_params = {k: float(data[k]) for k in ("D", "por", "rho_s", "k_f", "n_f", "sol")}
    return dict(
        sample=sample,
        t_end=t_end,
        t_hat=t_hat,
        x=x,
        u_ref=u_ref,
        X_grid=X_grid,
        u_grid=u_grid,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        physical_params=physical_params,
    )


def save_results(stem: str, history: dict, **arrays) -> Path:
    """Write results/{stem}.npz (read by plot_results.py and animate.py)."""
    out = ROOT / "results" / f"{stem}.npz"
    out.parent.mkdir(exist_ok=True)
    np.savez(out, **arrays, **{f"history_{k}": v for k, v in history.items()})
    print(f"saved {out}")
    return out


# --------------------------------------------------------------------------------------
# The physics-informed network
# --------------------------------------------------------------------------------------
class PhysicsInformedNN(ABC):
    """Network u(x, t_hat) and the physics-informed residual f(x, t_hat).

    Subclasses add their data and implement `loss_terms()`:
        PINNSolution  (train_solution.py)   forward problem, parameters known
        PINNDiscovery (train_discovery.py)  inverse problem, parameters learned
    """

    # Names of the physical parameters returned by `get_params`; subclasses list the learned ones.
    learned: tuple = ()

    def __init__(self, layers, lower_bound, upper_bound, physical_params, t_end):
        self.layers = layers  # e.g. [2, 50, 50, 50, 50, 50, 1]
        self.lower_bound = to_tensor(lower_bound)  # (x, t_hat) of the domain corner (0, 0)
        self.upper_bound = to_tensor(upper_bound)  # (x, t_hat) of the domain corner (1, 1)
        self.physical_params = physical_params  # D, por, rho_s, k_f, n_f, sol
        self.t_end = t_end  # final time in seconds

        # Steps 0.1 + 0.2: build the network and initialise its weights (Xavier).
        # `self.params` collects everything the optimizers update.
        self.weights, self.biases = self.initialize_NN(layers)
        self.params = self.weights + self.biases
        self.history: list = []
        self.monitor = None  # optional live plot, set in train()

    # ---- network (copied from the repo, translated to PyTorch) ----------------------
    def initialize_NN(self, layers):
        weights = []
        biases = []
        num_layers = len(layers)
        for l in range(0, num_layers - 1):
            W = self.xavier_init(size=[layers[l], layers[l + 1]])
            b = torch.zeros([1, layers[l + 1]], dtype=DTYPE, device=DEVICE, requires_grad=True)
            weights.append(W)
            biases.append(b)
        return weights, biases

    def xavier_init(self, size):
        in_dim = size[0]
        out_dim = size[1]
        xavier_stddev = np.sqrt(2 / (in_dim + out_dim))
        W = torch.empty([in_dim, out_dim], dtype=DTYPE, device=DEVICE)
        # tf.truncated_normal cuts at two standard deviations
        torch.nn.init.trunc_normal_(W, std=xavier_stddev, a=-2 * xavier_stddev, b=2 * xavier_stddev)
        return W.requires_grad_(True)

    def neural_net(self, X):
        num_layers = len(self.weights) + 1

        # H: activations of the current layer, W / b: weights / biases, Y: network output (names as in the repo)
        H = 2.0 * (X - self.lower_bound) / (self.upper_bound - self.lower_bound) - 1.0  # Step 0.3: inputs -> [-1, 1]
        for l in range(0, num_layers - 2):
            W = self.weights[l]
            b = self.biases[l]
            H = torch.tanh(torch.add(torch.matmul(H, W), b))
        W = self.weights[-1]
        b = self.biases[-1]
        Y = torch.add(torch.matmul(H, W), b)
        return Y

    def net_u(self, x, t):
        u = self.neural_net(torch.cat([x, t], 1))
        return u

    # ---- physics ---------------------------------------------------------------------
    def get_params(self):
        """Return (D, k_f, n_f). Fixed to the true values here; the discovery model overrides this."""
        return self.physical_params["D"], self.physical_params["k_f"], self.physical_params["n_f"]

    def retardation(self, u, k_f, n_f):
        """Freundlich retardation factor R(u) = 1 + (1-por)/por * rho_s * k_f * n_f * u^(n_f-1)."""
        por, rho_s = self.physical_params["por"], self.physical_params["rho_s"]
        u = torch.clamp(u, min=1e-6)  # the PDEBench generator uses u + 1e-6; clip avoids NaN for u < 0
        return 1 + (1 - por) / por * rho_s * k_f * n_f * u ** (n_f - 1)

    def net_f(self, x, t):
        """Residual f = R(u) * u_t_hat - D*T * u_xx  (physical form: u_t = D / R(u) * u_xx)."""
        D, k_f, n_f = self.get_params()
        u = self.net_u(x, t)
        u_t = gradients(u, t)  # du/dt_hat (t_hat = t / T)
        u_x = gradients(u, x)  # du/dx
        u_xx = gradients(u_x, x)  # d2u/dx2
        f = self.retardation(u, k_f, n_f) * u_t - D * self.t_end * u_xx
        return f

    # ---- loss ------------------------------------------------------------------------
    @abstractmethod
    def loss_terms(self) -> dict:
        """Return the loss terms as {name: scalar tensor}; implemented by every subclass.

        Abstract: PhysicsInformedNN itself cannot be instantiated, only PINNSolution / PINNDiscovery.
        """

    def loss(self):
        """Step 7: total loss = sum of all terms."""
        terms = self.loss_terms()
        self.last_terms = {k: v.detach() for k, v in terms.items()}
        return sum(terms.values())

    def record(self) -> dict:
        """Scalars to log: total loss, every loss term and the learned physical parameters."""
        entry = {"loss": sum(float(v) for v in self.last_terms.values())}
        entry.update({name: float(value) for name, value in self.last_terms.items()})
        for name, value in zip(("D", "k_f", "n_f"), self.get_params()):
            if name in self.learned:
                entry[name] = float(torch.as_tensor(value).detach())
        return entry

    def _log(self, progress_bar, phase: int, iteration: int, show: bool = True) -> None:
        """Store one history entry (phase 0 = Adam, 1 = L-BFGS-B) and update the tqdm bar."""
        entry = self.record()
        self.history.append({"phase": phase, "iteration": iteration, **entry})
        if show:
            progress_bar.set_postfix({k: f"{v:.3e}" for k, v in entry.items()})
        if self.monitor is not None and iteration % self.monitor.every == 0:
            self.monitor.update(self, entry, iteration, phase)

    # ---- training --------------------------------------------------------------------
    def train(self, n_adam: int, maxiter: int, monitor=None) -> dict:
        """Adam for `n_adam` iterations, then L-BFGS-B for up to `maxiter` iterations.

        Ctrl-C stops the current phase and keeps the current weights, so a long
        L-BFGS-B run can be cut short without losing the result.
        `monitor` is an optional live_plot.LivePlot that is refreshed during training.
        Returns the logged history as a dict of numpy arrays.
        """
        self.history = []
        self.monitor = monitor

        # --- Phase 1: Adam (like `train_op_Adam` in the repo; default learning rate 1e-3) ---
        optimizer_Adam = torch.optim.Adam(self.params)
        progress_bar = tqdm(range(n_adam), desc="Adam     ", unit="it")
        try:
            for iteration in progress_bar:  # Step 10: repeat
                # Steps 1-7: forward passes at data and collocation points, residual f, loss
                loss = self.loss()
                # Step 8: gradient of the loss w.r.t. the parameters (backpropagation)
                optimizer_Adam.zero_grad()
                loss.backward()
                # Step 9: parameter update
                optimizer_Adam.step()
                if iteration % 10 == 0:
                    self._log(progress_bar, phase=0, iteration=iteration)
        except KeyboardInterrupt:
            progress_bar.close()
            print("Adam interrupted, continuing with L-BFGS-B (Ctrl-C again keeps the current weights).")

        # --- Phase 2: L-BFGS-B (replaces `ScipyOptimizerInterface`, same options) ---
        # scipy works on one flat vector `theta` holding all trainable parameters
        def get_parameter_vector():
            return np.concatenate([param.detach().cpu().numpy().ravel() for param in self.params]).astype(np.float64)

        def set_parameter_vector(theta):
            i = 0
            with torch.no_grad():
                for param in self.params:
                    n = param.numel()
                    param.copy_(torch.as_tensor(theta[i : i + n]).view_as(param))
                    i += n

        def loss_and_gradient(theta):
            """Loss and gradient at theta, as required by scipy (jac=True).

            Runs Steps 1-8 once. L-BFGS-B performs Step 9 itself and calls this function
            several times per iteration (line search), so evaluations > iterations.
            """
            set_parameter_vector(theta)
            for param in self.params:
                param.grad = None
            loss = self.loss()
            loss.backward()
            gradient = np.concatenate(
                [
                    (param.grad if param.grad is not None else torch.zeros_like(param)).cpu().numpy().ravel()
                    for param in self.params
                ]
            )
            return loss.item(), gradient.astype(np.float64)

        # last accepted parameter vector and number of completed L-BFGS-B iterations
        state = {"theta": get_parameter_vector(), "iterations": 0}
        progress_bar = tqdm(total=maxiter, desc="L-BFGS-B ", unit="it")

        def callback(theta):
            """Called by scipy after every completed iteration."""
            state["theta"] = np.array(theta, copy=True)
            state["iterations"] += 1
            progress_bar.update(1)
            self._log(progress_bar, phase=1, iteration=n_adam + state["iterations"], show=state["iterations"] % 10 == 0)

        try:  # Step 11: stops at maxiter/maxfun or convergence
            result = minimize(
                loss_and_gradient,
                state["theta"],
                jac=True,
                method="L-BFGS-B",
                callback=callback,
                options={
                    "maxiter": maxiter,
                    "maxfun": 50000,
                    "maxcor": 50,
                    "maxls": 50,
                    "ftol": 1.0 * np.finfo(float).eps,
                },
            )
            set_parameter_vector(result.x)
            progress_bar.close()
            print(
                f"L-BFGS-B finished: {result.message} (iterations: {result.nit}, function evaluations: {result.nfev})"
            )
        except KeyboardInterrupt:
            set_parameter_vector(state["theta"])
            progress_bar.close()
            print("L-BFGS-B interrupted, keeping the weights of the last completed iteration.")

        return self.history_arrays()

    def history_arrays(self) -> dict:
        """Convert the list of log records into a dict of numpy arrays (one entry per key)."""
        if not self.history:
            return {}
        return {k: np.array([h[k] for h in self.history]) for k in self.history[0]}

    # ---- prediction ------------------------------------------------------------------
    def predict(self, X_points, chunk: int = 20000):
        """Evaluate u at the points X (columns: x, t_hat) and return a numpy array of shape (N, 1)."""
        out = []
        with torch.no_grad():
            for i in range(0, len(X_points), chunk):
                X = to_tensor(X_points[i : i + chunk])
                out.append(self.net_u(X[:, 0:1], X[:, 1:2]).cpu().numpy())
        return np.vstack(out)
