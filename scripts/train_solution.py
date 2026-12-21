"""Data-driven SOLUTION of the diffusion-sorption equation (continuous time, forward problem).

Counterpart of the repo examples
    appendix/continuous_time_inference (Burgers)/Burgers.py
    main/continuous_time_inference (Schrodinger)/Schrodinger.py
(the sampling of initial and boundary points is taken from the Schrodinger example).

The PDE and all of its parameters are known. The network only sees
    * the initial condition   u(0, x)   = u_0              at N0 random depths
    * the Dirichlet condition u(t, 0)   = 1                at Nb random times   (soil surface)
    * the Robin condition     u(t, 1)   = D * u_x(t, 1)    at the same times    (bottom)
and the physics residual f at N_f collocation points. The reference solution is used only
for the initial values and for the final error, never for training.

    MSE = MSE_0 + MSE_b + MSE_f          (README, Sec. 3 (A))

Usage:
    uv run scripts/train_solution.py [--sample 0] [--seed 1234] [--n_adam 5000] [--maxiter 50000]
Output:
    results/solution_sample{S}_seed{R}.npz   (read by plot_results.py and animate.py)
"""

import argparse
import time

import numpy as np
import torch

from pinn_core import (DEVICE, PhysicsInformedNN, add_common_args, gradients, load_problem, lhs,
                       save_results, set_seed, to_tensor)


class PINNSolution(PhysicsInformedNN):
    # Initialize the class
    def __init__(self, x0, u0, tb, X_f, layers, lb, ub, phys, t_end):
        super().__init__(layers, lb, ub, phys, t_end)

        # Initial data: u(0, x0) = u0
        self.x0 = to_tensor(x0)
        self.t0 = torch.zeros_like(self.x0)
        self.u0 = to_tensor(u0)

        # Boundary points: surface x = 0 (Dirichlet) and bottom x = 1 (Robin), same times tb.
        # The bottom points need requires_grad because the Robin condition contains u_x.
        self.t_b = to_tensor(tb)
        self.x_top = torch.zeros_like(self.t_b)
        self.x_bot = torch.ones_like(self.t_b).requires_grad_(True)

        # Collocation points for the residual f (derivatives w.r.t. x and t are taken here)
        self.x_f = to_tensor(X_f[:, 0:1]).requires_grad_(True)
        self.t_f = to_tensor(X_f[:, 1:2]).requires_grad_(True)

    def loss_terms(self):
        D = self.get_params()[0]

        # Steps 1-2: network at the data points -> MSE_0 (initial) and MSE_b (boundary)
        u0_pred = self.net_u(self.x0, self.t0)
        u_top = self.net_u(self.x_top, self.t_b)
        u_bot = self.net_u(self.x_bot, self.t_b)
        u_bot_x = gradients(u_bot, self.x_bot)

        # Steps 3-6: network at the collocation points, autodiff, residual f -> MSE_f
        f_pred = self.net_f(self.x_f, self.t_f)

        return {
            "ic": torch.mean((self.u0 - u0_pred) ** 2),
            "bc": torch.mean((u_top - self.phys["sol"]) ** 2) + torch.mean((u_bot - D * u_bot_x) ** 2),
            "f": torch.mean(f_pred ** 2),
        }


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--n0", type=int, default=100, help="N0: initial points")
    parser.add_argument("--nb", type=int, default=100, help="Nb: boundary times per boundary (max. 101 = time steps)")
    parser.add_argument("--nf", type=int, default=10000, help="N_f: collocation points")
    args = parser.parse_args()

    set_seed(args.seed)

    N0, N_b, N_f = args.n0, args.nb, args.nf
    layers = [2] + [args.width] * args.depth + [1]

    P = load_problem(args.sample)
    t, x, Exact = P["t"], P["x"], P["Exact"]            # t is t_hat in [0, 1]; Exact has shape (N_t, N_x)
    X_star, u_star, lb, ub = P["X_star"], P["u_star"], P["lb"], P["ub"]

    ###########################
    # Step 0.4: data points with known values (initial and boundary conditions)

    idx_x = np.random.choice(x.shape[0], N0, replace=False)
    x0 = x[idx_x, :]
    u0 = Exact[0:1, idx_x].T

    idx_t = np.random.choice(t.shape[0], N_b, replace=False)
    tb = t[idx_t, :]

    # Step 0.5: collocation points without known values (Latin hypercube)
    X_f = lb + (ub - lb) * lhs(2, N_f)
    # as in Burgers.py: the initial and boundary points are collocation points as well
    X_data = np.vstack([np.hstack((x0, np.zeros_like(x0))),
                        np.hstack((np.zeros_like(tb), tb)),
                        np.hstack((np.ones_like(tb), tb))])
    X_f = np.vstack((X_f, X_data))

    model = PINNSolution(x0, u0, tb, X_f, layers, lb, ub, P["phys"], P["t_end"])

    start_time = time.time()
    history = model.train(args.n_adam, args.maxiter)
    elapsed = time.time() - start_time
    print('Training time: %.4f' % (elapsed))

    # Step 12: prediction on the full grid; Step 13: relative L2 error against the reference
    u_pred = model.predict(X_star)

    error_u = np.linalg.norm(u_star - u_pred, 2) / np.linalg.norm(u_star, 2)
    print('Error u: %e' % (error_u))

    # The grid is regular, so a reshape replaces the griddata call of the repo examples.
    U_pred = u_pred.reshape(Exact.shape)

    save_results(f"solution_sample{args.sample}_seed{args.seed}", history,
                 mode="solution", sample=args.sample, seed=args.seed, layers=np.array(layers),
                 x=x.ravel(), t=t.ravel() * P["t_end"], u_ref=Exact, u_pred=U_pred,
                 X_train=np.hstack((X_data[:, 0:1], X_data[:, 1:2] * P["t_end"])),   # (x, t in s)
                 error_u=error_u, training_time=elapsed, device=str(DEVICE))
