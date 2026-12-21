"""Live training monitor: a matplotlib window that is updated while the PINN trains.

Panels
    1. Loss       - total loss and every loss term (log scale)
    2. Error      - relative L2 error of the prediction against the reference solution
    3. Parameters - learned / true value of each learned parameter (discovery only)

The reference solution is used here only for monitoring. It never enters the loss.
The window is refreshed every `every` iterations (predicting on the evaluation grid costs time).
At the end the figure is saved as PNG.

Used by train_solution.py and train_discovery.py via the option --live.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


class LivePlot:
    def __init__(self, X_eval, u_eval, learned=(), true_values=None, every=100, title=""):
        """
        X_eval      points (x, t_hat) at which the error is evaluated, shape (N, 2)
        u_eval      reference values at these points, shape (N, 1)
        learned     names of the learned parameters, e.g. ("D", "k_f"); empty for the solution problem
        true_values dict with the true parameter values (for the ratio learned / true)
        every       refresh interval in iterations
        """
        self.X_eval, self.u_eval = X_eval, u_eval
        self.learned, self.true_values = learned, true_values or {}
        self.every = every

        # collected values for the curves
        self.iterations, self.errors = [], []
        self.losses: dict = {}                  # name -> list of values
        self.params: dict = {name: [] for name in learned}
        self.lbfgs_start = None                 # iteration at which L-BFGS-B starts

        plt.ion()                               # interactive mode: the window updates without blocking
        n_panels = 3 if learned else 2
        self.fig, self.axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 4))
        self.fig.suptitle(title)
        ax_loss, ax_error = self.axes[0], self.axes[1]
        ax_loss.set(title="Loss", xlabel="iteration", yscale="log")
        ax_error.set(title="Relative $L_2$ error vs. reference", xlabel="iteration", yscale="log")
        self.error_line, = ax_error.plot([], [], "k-")
        self.loss_lines: dict = {}
        self.param_lines = {}
        if learned:
            ax_param = self.axes[2]
            ax_param.set(title="Learned / true value", xlabel="iteration", yscale="log")
            ax_param.axhline(1.0, color="k", linestyle="--", linewidth=1)
            for name in learned:
                self.param_lines[name], = ax_param.plot([], [], label=name)
            ax_param.legend(frameon=False)
        self.fig.tight_layout()
        plt.show(block=False)

    def update(self, model, entry: dict, iteration: int, phase: int) -> None:
        """Add one point to every curve and redraw. Called from PhysicsInformedNN.train()."""
        u_pred = model.predict(self.X_eval)
        error = np.linalg.norm(self.u_eval - u_pred) / np.linalg.norm(self.u_eval)

        self.iterations.append(iteration)
        self.errors.append(error)
        for name, value in entry.items():
            if name in self.params:
                self.params[name].append(value / self.true_values[name])
            else:
                self.losses.setdefault(name, []).append(value)

        # first update: create one line per loss term
        ax_loss = self.axes[0]
        for name in self.losses:
            if name not in self.loss_lines:
                self.loss_lines[name], = ax_loss.plot([], [], label=name, linewidth=2 if name == "loss" else 1)
                ax_loss.legend(frameon=False, fontsize=8)
        if phase == 1 and self.lbfgs_start is None:
            self.lbfgs_start = iteration
            for ax in self.axes:
                ax.axvline(iteration, color="gray", linestyle=":", linewidth=1)

        for name, line in self.loss_lines.items():
            line.set_data(self.iterations, self.losses[name])
        self.error_line.set_data(self.iterations, self.errors)
        for name, line in self.param_lines.items():
            line.set_data(self.iterations, self.params[name])
        for ax in self.axes:
            ax.relim()
            ax.autoscale_view()
        self.axes[1].set_title(f"Relative $L_2$ error vs. reference: {error:.2e}")

        self.fig.canvas.draw_idle()
        plt.pause(0.001)                        # let the GUI process the redraw

    def finish(self, path: Path) -> None:
        """Save the final state of the monitor and keep the window open until it is closed."""
        path.parent.mkdir(exist_ok=True)
        self.fig.savefig(path, dpi=150)
        print(f"saved {path}")
        print("Close the live window to exit.")
        plt.ioff()
        plt.show()
