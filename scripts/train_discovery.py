"""Data-driven DISCOVERY of physical parameters in the diffusion-sorption equation (continuous time).

Counterpart of the repo examples
    appendix/continuous_time_identification (Burgers)/Burgers.py   (training loop, log-space parameter)
    main/continuous_time_identification (Navier-Stokes)/NavierStokes.py   (noise recipe)

The PDE form is known, but its parameters are not. They become trainable variables next to the
network weights, and the network is fitted to scattered measurements of u inside the domain
(no separate initial/boundary data). The collocation points are the same as the data points.

    MSE = MSE_u + MSE_f                  (README, Sec. 3 (B))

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

from pinn_core import (DEVICE, PhysicsInformedNN, add_common_args, load_problem, save_results,
                       set_seed, to_tensor)

LEARN_CHOICES = {"D": ("D",), "D_kf": ("D", "k_f"), "D_kf_nf": ("D", "k_f", "n_f")}


class PINNDiscovery(PhysicsInformedNN):
    # Initialize the class
    def __init__(self, X, u, layers, lb, ub, phys, t_end, learn):
        super().__init__(layers, lb, ub, phys, t_end)

        self.x = to_tensor(X[:, 0:1]).requires_grad_(True)
        self.t = to_tensor(X[:, 1:2]).requires_grad_(True)
        self.u = to_tensor(u)

        # Initialize parameters. Positive quantities are learned in log space, as lambda_2 in the
        # repo (initial value -6.0 there, i.e. D = exp(-6) = 2.5e-3). All guesses are off on purpose.
        self.learned = learn
        self.lambda_D = torch.tensor([-6.0], dtype=torch.float64, device=DEVICE, requires_grad=True)
        self.params.append(self.lambda_D)
        if "k_f" in learn:
            self.lambda_kf = torch.tensor([np.log(1e-3)], dtype=torch.float64, device=DEVICE, requires_grad=True)
            self.params.append(self.lambda_kf)
        if "n_f" in learn:
            self.n_f_var = torch.tensor([1.0], dtype=torch.float64, device=DEVICE, requires_grad=True)
            self.params.append(self.n_f_var)

    def get_params(self):
        """(D, k_f, n_f): learned values where requested, true values otherwise."""
        D = torch.exp(self.lambda_D)
        k_f = torch.exp(self.lambda_kf) if "k_f" in self.learned else self.phys["k_f"]
        n_f = self.n_f_var if "n_f" in self.learned else self.phys["n_f"]
        return D, k_f, n_f

    def loss_terms(self):
        u_pred = self.net_u(self.x, self.t)
        f_pred = self.net_f(self.x, self.t)
        return {"u": torch.mean((self.u - u_pred) ** 2),
                "f": torch.mean(f_pred ** 2)}


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--learn", choices=LEARN_CHOICES, default="D", help="which parameters are unknown")
    parser.add_argument("--n_u", type=int, default=2000, help="N_u: number of measurements")
    parser.add_argument("--noise", type=float, default=0.0, help="relative noise level, e.g. 0.01 for 1 %%")
    args = parser.parse_args()

    set_seed(args.seed)

    N_u = args.n_u
    layers = [2] + [args.width] * args.depth + [1]
    learn = LEARN_CHOICES[args.learn]

    P = load_problem(args.sample)
    t, x, Exact = P["t"], P["x"], P["Exact"]            # t is t_hat in [0, 1]; Exact has shape (N_t, N_x)
    X_star, u_star, lb, ub = P["X_star"], P["u_star"], P["lb"], P["ub"]

    ######################################################################
    ######################## Training data ###############################
    ######################################################################
    noise = args.noise

    # Steps 0.4 + 0.5: N_u scattered measurements; they also serve as collocation points
    idx = np.random.choice(X_star.shape[0], N_u, replace=False)
    X_u_train = X_star[idx, :]
    u_train = u_star[idx, :]

    # noise recipe of the Navier-Stokes identification example
    u_train = u_train + noise * np.std(u_train) * np.random.randn(u_train.shape[0], u_train.shape[1])

    model = PINNDiscovery(X_u_train, u_train, layers, lb, ub, P["phys"], P["t_end"], learn)

    start_time = time.time()
    history = model.train(args.n_adam, args.maxiter)
    elapsed = time.time() - start_time
    print('Training time: %.4f' % (elapsed))

    # Step 12: prediction on the full grid; Step 13: errors of u and of the learned parameters
    u_pred = model.predict(X_star)

    error_u = np.linalg.norm(u_star - u_pred, 2) / np.linalg.norm(u_star, 2)
    print('Error u: %e' % (error_u))

    # Learned parameters vs. truth, relative error in percent (like error_lambda_2 in the repo)
    final, truth, errors = {}, {}, {}
    for name, value in zip(("D", "k_f", "n_f"), model.get_params()):
        value = float(torch.as_tensor(value).detach())
        truth[name] = P["phys"][name]
        if name in learn:
            final[name] = value
            errors[name] = np.abs(value - truth[name]) / truth[name] * 100
            print('%s: learned %.6e, true %.6e, error %.5f%%' % (name, value, truth[name], errors[name]))

    U_pred = u_pred.reshape(Exact.shape)

    stem = f"discovery_sample{args.sample}_seed{args.seed}_{args.learn}_noise{noise:g}"
    save_results(stem, history,
                 mode="discovery", sample=args.sample, seed=args.seed, layers=np.array(layers),
                 learn=np.array(learn), noise=noise,
                 x=x.ravel(), t=t.ravel() * P["t_end"], u_ref=Exact, u_pred=U_pred,
                 X_train=np.hstack((X_u_train[:, 0:1], X_u_train[:, 1:2] * P["t_end"])),   # (x, t in s)
                 error_u=error_u, training_time=elapsed, device=str(DEVICE),
                 **{f"final_{k}": v for k, v in final.items()},
                 **{f"true_{k}": v for k, v in truth.items()},
                 **{f"error_{k}": v for k, v in errors.items()})
