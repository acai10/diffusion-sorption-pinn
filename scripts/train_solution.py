"""Data-driven SOLUTION of the diffusion-sorption equation (continuous time, forward problem).

Counterpart of the repo examples
    appendix/continuous_time_inference (Burgers)/Burgers.py
    main/continuous_time_inference (Schrodinger)/Schrodinger.py
(the sampling of initial and boundary points is taken from the Schrodinger example).

The PDE and all of its parameters are known. The network only sees
    * the initial condition   u(0, x) = u_0              at n_initial random depths
    * the Dirichlet condition u(t, 0) = 1                at n_boundary random times   (soil surface)
    * the Robin condition     u(t, 1) = D * u_x(t, 1)    at the same times            (bottom)
and the physics residual f at n_collocation collocation points. The reference solution is used
only for the initial values and for the final error, never for training.

    loss = MSE_initial + MSE_boundary + MSE_physics       (paper: MSE_0 + MSE_b + MSE_f; README, Sec. 3 (A))

Usage:
    uv run scripts/train_solution.py [--sample 0] [--seed 1234] [--n_adam 5000] [--maxiter 50000]
Output:
    results/solution_sample{S}_seed{R}.npz   (read by plot_results.py and animate.py)
"""

import argparse
import time

import numpy as np
import torch
from pinn_core import (
    DEVICE,
    PhysicsInformedNN,
    add_common_args,
    gradients,
    lhs,
    load_problem,
    save_results,
    set_seed,
    to_tensor,
)


class PINNSolution(PhysicsInformedNN):
    # Initialize the class
    def __init__(
        self, x_initial, u_initial, t_boundary, X_collocation, layers, lower_bound, upper_bound, physical_params, t_end
    ):
        super().__init__(layers, lower_bound, upper_bound, physical_params, t_end)

        # Initial condition: u(t = 0, x_initial) = u_initial
        self.x_initial = to_tensor(x_initial)
        self.t_initial = torch.zeros_like(self.x_initial)
        self.u_initial = to_tensor(u_initial)

        # Boundary points at the same times: soil surface x = 0 (Dirichlet) and bottom x = 1 (Robin).
        # The bottom points need requires_grad because the Robin condition contains du/dx.
        self.t_boundary = to_tensor(t_boundary)
        self.x_surface = torch.zeros_like(self.t_boundary)
        self.x_bottom = torch.ones_like(self.t_boundary).requires_grad_(True)

        # Collocation points for the PDE residual (derivatives w.r.t. x and t are taken here)
        self.x_collocation = to_tensor(X_collocation[:, 0:1]).requires_grad_(True)
        self.t_collocation = to_tensor(X_collocation[:, 1:2]).requires_grad_(True)

    def loss_terms(self):
        D = self.get_params()[0]
        u_surface_true = self.physical_params["sol"]  # concentration at the surface (= 1)

        # Steps 1-2: network at the points with known values -> initial and boundary loss
        u_initial_pred = self.net_u(self.x_initial, self.t_initial)
        u_surface_pred = self.net_u(self.x_surface, self.t_boundary)
        u_bottom_pred = self.net_u(self.x_bottom, self.t_boundary)
        du_dx_bottom = gradients(u_bottom_pred, self.x_bottom)

        # Steps 3-6: network at the collocation points, autodiff, PDE residual f -> physics loss
        residual = self.net_f(self.x_collocation, self.t_collocation)

        return {
            "initial": torch.mean((self.u_initial - u_initial_pred) ** 2),
            "boundary": torch.mean((u_surface_pred - u_surface_true) ** 2)  # Dirichlet: u = 1
            + torch.mean((u_bottom_pred - D * du_dx_bottom) ** 2),  # Robin: u = D u_x
            "physics": torch.mean(residual**2),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--n_initial", type=int, default=100, help="points on the initial condition (paper: N_0)")
    parser.add_argument(
        "--n_boundary",
        type=int,
        default=100,
        help="boundary times, used at surface and bottom (paper: N_b; max. 101 = time steps)",
    )
    parser.add_argument("--n_collocation", type=int, default=10000, help="collocation points (paper: N_f)")
    args = parser.parse_args()

    set_seed(args.seed)

    layers = [2] + [args.width] * args.depth + [1]

    problem = load_problem(args.sample)
    t_hat, x, u_ref = problem["t_hat"], problem["x"], problem["u_ref"]  # u_ref has shape (n_t, n_x)
    X_grid, u_grid = problem["X_grid"], problem["u_grid"]
    lower_bound, upper_bound = problem["lower_bound"], problem["upper_bound"]

    ###########################
    # Step 0.4: points with known values (initial and boundary conditions)

    idx_depth = np.random.choice(x.shape[0], args.n_initial, replace=False)
    x_initial = x[idx_depth, :]
    u_initial = u_ref[0:1, idx_depth].T

    idx_time = np.random.choice(t_hat.shape[0], args.n_boundary, replace=False)
    t_boundary = t_hat[idx_time, :]

    # Step 0.5: collocation points without known values (Latin hypercube)
    X_collocation = lower_bound + (upper_bound - lower_bound) * lhs(2, args.n_collocation)
    # as in Burgers.py: the initial and boundary points are collocation points as well
    X_known = np.vstack(
        [
            np.hstack((x_initial, np.zeros_like(x_initial))),  # (x, t = 0)
            np.hstack((np.zeros_like(t_boundary), t_boundary)),  # (x = 0, t)
            np.hstack((np.ones_like(t_boundary), t_boundary)),
        ]
    )  # (x = 1, t)
    X_collocation = np.vstack((X_collocation, X_known))

    model = PINNSolution(
        x_initial,
        u_initial,
        t_boundary,
        X_collocation,
        layers,
        lower_bound,
        upper_bound,
        problem["physical_params"],
        problem["t_end"],
    )

    # Optional live window (--live): loss, error against the reference and learned parameters.
    # The error is evaluated on every 8th grid point to keep the refresh cheap.
    monitor = None
    if args.live:
        from plotting.live_plot import LivePlot

        monitor = LivePlot(
            X_grid[::8],
            u_grid[::8],
            every=args.live_every,
            title=f"Data-driven solution, sample {args.sample}, seed {args.seed}",
        )

    start_time = time.time()
    history = model.train(args.n_adam, args.maxiter, monitor)
    elapsed = time.time() - start_time
    print("Training time: %.4f" % (elapsed))

    # Step 12: prediction on the full grid; Step 13: relative L2 error against the reference
    u_pred = model.predict(X_grid)

    error_u = np.linalg.norm(u_grid - u_pred, 2) / np.linalg.norm(u_grid, 2)
    print("Error u: %e" % (error_u))

    # The grid is regular, so a reshape replaces the griddata call of the repo examples.
    u_pred_grid = u_pred.reshape(u_ref.shape)

    t_end = problem["t_end"]
    stem = f"solution_sample{args.sample}_seed{args.seed}"
    save_results(
        stem,
        history,
        mode="solution",
        sample=args.sample,
        seed=args.seed,
        layers=np.array(layers),
        x=x.ravel(),
        t=t_hat.ravel() * t_end,
        u_ref=u_ref,
        u_pred=u_pred_grid,
        X_train=np.hstack((X_known[:, 0:1], X_known[:, 1:2] * t_end)),  # (x, t in s)
        error_u=error_u,
        training_time=elapsed,
        device=str(DEVICE),
        **(monitor.arrays() if monitor is not None else {}),  # error curve of --live
    )

    if monitor is not None:
        monitor.finish(close=args.live_close)
