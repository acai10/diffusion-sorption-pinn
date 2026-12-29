"""Data-driven DISCOVERY of physical parameters in the diffusion-sorption equation (continuous time).

Counterpart of the repo examples
    appendix/continuous_time_identification (Burgers)/Burgers.py   (training loop, log-space parameter)
    main/continuous_time_identification (Navier-Stokes)/NavierStokes.py   (noise recipe)

The PDE form is known, but its parameters are not. They become trainable variables next to the
network weights, and the network is fitted to scattered measurements of u inside the domain
(no separate initial/boundary data). The collocation points are the same as the data points.

    loss = MSE_data + MSE_physics       (paper: MSE_u + MSE_f; README, "Loss" (B))

--learn selects which parameters are unknown (true values in brackets):
    D         diffusion coefficient D                     (5.0e-4)
    D_kf      D and Freundlich coefficient k_f            (5.0e-4, 3.5e-4)
    D_kf_nf   D, k_f and Freundlich exponent n_f          (5.0e-4, 3.5e-4, 0.874)
Parameters that are not learned are fixed to their true value.

Usage:
    uv run scripts/train_discovery.py [--learn D] [--noise 0.01] [--sample 0] [--seed 1234]
Output:
    results/discovery_sample{S}_seed{R}_{learn}_noise{N}.npz   (read by plot_results.py and animate.py)
"""

import argparse
import time

import numpy as np
import torch
from pinn_core import DEVICE, PhysicsInformedNN, add_common_args, load_problem, save_results, set_seed, to_tensor

LEARN_CHOICES = {"D": ("D",), "D_kf": ("D", "k_f"), "D_kf_nf": ("D", "k_f", "n_f")}


class PINNDiscovery(PhysicsInformedNN):
    # Initialize the class
    def __init__(self, X_data, u_data, layers, lower_bound, upper_bound, physical_params, t_end, learn):
        super().__init__(layers, lower_bound, upper_bound, physical_params, t_end)

        # Measurements u_data at the points (x_data, t_data); also used as collocation points
        self.x_data = to_tensor(X_data[:, 0:1]).requires_grad_(True)
        self.t_data = to_tensor(X_data[:, 1:2]).requires_grad_(True)
        self.u_data = to_tensor(u_data)

        # Unknown parameters (lambda in the paper). Positive quantities are learned as their logarithm,
        # like lambda_2 in the repo (initial value -6.0 there, i.e. D = exp(-6) = 2.5e-3).
        # All initial guesses are off on purpose.
        self.learned = learn
        self.log_D = torch.tensor([-6.0], dtype=torch.float64, device=DEVICE, requires_grad=True)
        self.params.append(self.log_D)
        if "k_f" in learn:
            self.log_k_f = torch.tensor([np.log(1e-3)], dtype=torch.float64, device=DEVICE, requires_grad=True)
            self.params.append(self.log_k_f)
        if "n_f" in learn:
            self.n_f_learned = torch.tensor([1.0], dtype=torch.float64, device=DEVICE, requires_grad=True)
            self.params.append(self.n_f_learned)

    def get_params(self):
        """(D, k_f, n_f): learned values where requested, true values otherwise."""
        D = torch.exp(self.log_D)
        k_f = torch.exp(self.log_k_f) if "k_f" in self.learned else self.physical_params["k_f"]
        n_f = self.n_f_learned if "n_f" in self.learned else self.physical_params["n_f"]
        return D, k_f, n_f

    def loss_terms(self):
        u_pred = self.net_u(self.x_data, self.t_data)
        residual = self.net_f(self.x_data, self.t_data)
        return {"data": torch.mean((self.u_data - u_pred) ** 2), "physics": torch.mean(residual**2)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--learn", choices=LEARN_CHOICES, default="D", help="which parameters are unknown")
    parser.add_argument("--n_data", type=int, default=2000, help="number of measurements (paper: N_u)")
    parser.add_argument("--noise", type=float, default=0.0, help="relative noise level, e.g. 0.01 for 1 %%")
    args = parser.parse_args()

    set_seed(args.seed)

    layers = [2] + [args.width] * args.depth + [1]
    learn = LEARN_CHOICES[args.learn]

    problem = load_problem(args.sample)
    t_hat, x, u_ref = problem["t_hat"], problem["x"], problem["u_ref"]  # u_ref has shape (n_t, n_x)
    X_grid, u_grid = problem["X_grid"], problem["u_grid"]
    physical_params, t_end = problem["physical_params"], problem["t_end"]

    ######################################################################
    ######################## Training data ###############################
    ######################################################################
    noise = args.noise

    # Steps 0.4 + 0.5: n_data scattered measurements; they also serve as collocation points
    idx = np.random.choice(X_grid.shape[0], args.n_data, replace=False)
    X_data = X_grid[idx, :]
    u_data = u_grid[idx, :]

    # noise recipe of the Navier-Stokes identification example
    u_data = u_data + noise * np.std(u_data) * np.random.randn(u_data.shape[0], u_data.shape[1])

    model = PINNDiscovery(
        X_data, u_data, layers, problem["lower_bound"], problem["upper_bound"], physical_params, t_end, learn
    )

    # Optional live window (--live): loss, error against the reference and learned parameters.
    # The error is evaluated on every 8th grid point to keep the refresh cheap.
    monitor = None
    if args.live:
        from plotting.live_plot import LivePlot

        monitor = LivePlot(
            X_grid[::8],
            u_grid[::8],
            learned=learn,
            true_values=physical_params,
            every=args.live_every,
            title=f"Data-driven discovery ({args.learn}, noise {noise:g}), sample {args.sample}, seed {args.seed}",
        )

    start_time = time.time()
    history = model.train(args.n_adam, args.maxiter, monitor)
    elapsed = time.time() - start_time
    print("Training time: %.4f" % (elapsed))

    # Step 12: prediction on the full grid; Step 13: errors of u and of the learned parameters
    u_pred = model.predict(X_grid)

    error_u = np.linalg.norm(u_grid - u_pred, 2) / np.linalg.norm(u_grid, 2)
    print("Error u: %e" % (error_u))

    # Learned parameters vs. truth, relative error in percent (like error_lambda_2 in the repo)
    learned_values, true_values, errors_percent = {}, {}, {}
    for name, value in zip(("D", "k_f", "n_f"), model.get_params()):
        value = float(torch.as_tensor(value).detach())
        true_values[name] = physical_params[name]
        if name in learn:
            learned_values[name] = value
            errors_percent[name] = np.abs(value - true_values[name]) / true_values[name] * 100
            print("%s: learned %.6e, true %.6e, error %.5f%%" % (name, value, true_values[name], errors_percent[name]))

    u_pred_grid = u_pred.reshape(u_ref.shape)

    stem = f"discovery_sample{args.sample}_seed{args.seed}_{args.learn}_noise{noise:g}"
    save_results(
        stem,
        history,
        mode="discovery",
        sample=args.sample,
        seed=args.seed,
        layers=np.array(layers),
        learn=np.array(learn),
        noise=noise,
        x=x.ravel(),
        t=t_hat.ravel() * t_end,
        u_ref=u_ref,
        u_pred=u_pred_grid,
        X_train=np.hstack((X_data[:, 0:1], X_data[:, 1:2] * t_end)),  # (x, t in s)
        error_u=error_u,
        training_time=elapsed,
        device=str(DEVICE),
        **(monitor.arrays() if monitor is not None else {}),  # error curve of --live
        **{f"final_{k}": v for k, v in learned_values.items()},
        **{f"true_{k}": v for k, v in true_values.items()},
        **{f"error_{k}": v for k, v in errors_percent.items()},
    )

    if monitor is not None:
        monitor.finish(close=args.live_close)
