"""Live training monitor: a matplotlib window that is updated while the PINN trains.

Panels
    1. Loss       - total loss and every loss term (log scale)
    2. Error      - relative L2 error of the prediction against the reference solution (in %)
    3. Parameters - learned / true value of each learned parameter (discovery only)

The reference solution is used here only for monitoring. It never enters the loss.
The window is refreshed every `every` iterations (predicting on the evaluation grid costs time).
The recorded error curve is stored in the result file; plot_training.py turns the run into an
animation (MP4 + GIF) of this monitor.

Used by train_solution.py and train_discovery.py via the option --live.
"""

import time

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from matplotlib.transforms import blended_transform_factory

# Colours: text inks plus a fixed categorical order (colour-blind safe as adjacent pairs).
INK = "#191919"  # total loss, main text
INK_MUTED = "#666666"  # axis labels, annotations
GRID = "#e6e6e6"
TITLE_PAD = 26  # space between panel title and plot area (room for the legend), in points
SERIES = ["#257de0", "#f47230", "#00b894"]  # blue, orange, aqua: loss terms / parameters

# Plain-language names of the loss terms shown in the legend
LOSS_LABELS = {
    "loss": "total",
    "initial": "initial cond.",
    "boundary": "boundary cond.",
    "data": "measurements",
    "physics": "PDE residual",
}


def style_axes(ax, title):
    """Recessive frame: no top/right spines, light horizontal grid, muted tick labels."""
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK, pad=TITLE_PAD)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    ax.tick_params(colors=INK_MUTED, labelsize=9, which="both")
    ax.grid(axis="y", which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("iteration", color=INK_MUTED, fontsize=10)
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(NullFormatter())  # no labels like "6 x 10^-1"


def value_label(ax):
    """Empty text at the right end of the title line; shows the current value of the panel."""
    return ax.annotate(
        "",
        xy=(1.0, 1.0),
        xycoords="axes fraction",
        xytext=(0, TITLE_PAD),
        textcoords="offset points",
        ha="right",
        va="baseline",
        fontsize=12,
        color=INK,
        fontweight="bold",
    )


def format_duration(seconds: float) -> str:
    """Seconds as h:mm:ss."""
    minutes, sec = divmod(int(round(seconds)), 60)
    return f"{minutes // 60}:{minutes % 60:02d}:{sec:02d}"


class LivePlot:
    def __init__(self, X_eval, u_eval, learned=(), true_values=None, every=100, title="", interactive=True):
        """
        X_eval      points (x, t_hat) at which the error is evaluated, shape (N, 2)
        u_eval      reference values at these points, shape (N, 1)
        learned     names of the learned parameters, e.g. ("D", "k_f"); empty for the solution problem
        true_values dict with the true parameter values (for the ratio learned / true)
        every       refresh interval in iterations
        interactive False: no window, used by plot_training.py to animate a finished run
        """
        self.interactive = interactive
        self.X_eval, self.u_eval = X_eval, u_eval
        self.learned, self.true_values = learned, true_values or {}
        self.every = every

        # collected values for the curves
        self.iterations, self.errors = [], []
        self.losses: dict = {}  # name -> list of values
        self.params: dict = {name: [] for name in learned}
        self.lbfgs_start = None  # iteration at which L-BFGS-B starts

        if interactive:
            plt.ion()  # interactive mode: the window updates without blocking
        n_panels = 3 if learned else 2
        self.fig, self.axes = plt.subplots(1, n_panels, figsize=(5.2 * n_panels, 4.4), layout="constrained")
        self.fig.set_facecolor("white")
        self.fig.get_layout_engine().set(wspace=0.06)  # room between a value label and the next panel title
        self.title = title
        self.fig.suptitle(title, fontsize=13, color=INK)
        self.start_time = time.time()  # the training starts right after the monitor is created
        self.elapsed: list = []  # seconds since the start, one value per point

        # Panel 1: loss terms (lines are created on the first update, when the term names are known)
        self.loss_lines: dict = {}
        style_axes(self.axes[0], "Loss")
        self.axes[0].yaxis.set_major_locator(LogLocator(base=10))
        self.loss_text = value_label(self.axes[0])

        # Panel 2: relative L2 error in percent
        ax_error = self.axes[1]
        style_axes(ax_error, "Relative $L_2$ error vs. reference")
        ax_error.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax_error.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:g} %"))
        (self.error_line,) = ax_error.plot([], [], color=INK, linewidth=2, marker="o", markersize=4)
        self.error_text = value_label(ax_error)

        # Panel 3 (discovery): learned / true value, 1 = correct. The legend shows the current
        # learned value next to the true one, the title line the deviation in percent (+ = too high).
        self.param_lines = {}
        if learned:
            ax_param = self.axes[2]
            style_axes(ax_param, "Learned / true value")
            ax_param.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            ax_param.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax_param.axhline(1.0, color=INK_MUTED, linestyle="--", linewidth=1)
            ax_param.text(
                0.01,
                1.0,
                "true value",
                transform=blended_transform_factory(ax_param.transAxes, ax_param.transData),
                ha="left",
                va="top",
                fontsize=9,
                color=INK_MUTED,
            )
            for name, color in zip(learned, SERIES):
                (self.param_lines[name],) = ax_param.plot(
                    [], [], color=color, linewidth=2, marker="o", markersize=4, label=name
                )
            self.param_legend = ax_param.legend(
                loc="upper right",
                bbox_to_anchor=(1.0, 0.92),  # below the "Adam | L-BFGS-B" labels
                frameon=True,
                framealpha=0.9,
                edgecolor="none",
                fontsize=9,
            )
            self.param_text = value_label(ax_param)

        if interactive:
            plt.show(block=False)

    def _mark_lbfgs_start(self, iteration):
        """Dotted line where Adam ends and L-BFGS-B begins, with the phase names at the top."""
        for ax in self.axes:
            ax.axvline(iteration, color=INK_MUTED, linestyle=":", linewidth=1)
            top = blended_transform_factory(ax.transData, ax.transAxes)
            ax.text(iteration, 0.98, " L-BFGS-B ", transform=top, ha="left", va="top", fontsize=8, color=INK_MUTED)
            ax.text(iteration, 0.98, " Adam ", transform=top, ha="right", va="top", fontsize=8, color=INK_MUTED)

    def update(self, model, entry: dict, iteration: int, phase: int) -> None:
        """Evaluate the error of the current network and add one point. Called from PhysicsInformedNN.train()."""
        u_pred = model.predict(self.X_eval)
        error = np.linalg.norm(self.u_eval - u_pred) / np.linalg.norm(self.u_eval)
        self.add_point(entry, iteration, phase, error)

    def add_point(
        self, entry: dict, iteration: int, phase: int, error: float, draw: bool = True, elapsed: float | None = None
    ) -> None:
        """Add one point to every curve and redraw. error may be NaN if it was not recorded; elapsed is the
        time since the start in seconds (measured now if None, NaN if unknown)."""
        elapsed = time.time() - self.start_time if elapsed is None else elapsed
        self.elapsed.append(elapsed)
        if np.isfinite(elapsed):
            self.fig.suptitle(f"{self.title}   |   elapsed {format_duration(elapsed)}", fontsize=13, color=INK)
        self.iterations.append(iteration)
        self.errors.append(error)
        for name, value in entry.items():
            if name in self.params:
                self.params[name].append(value / self.true_values[name])
            else:
                self.losses.setdefault(name, []).append(value)

        # first update: one line per loss term; the total in ink and thicker, the terms in fixed colours
        ax_loss = self.axes[0]
        if not self.loss_lines:
            (self.loss_lines["loss"],) = ax_loss.plot([], [], color=INK, linewidth=2.5, label="total", zorder=3)
            terms = [name for name in self.losses if name != "loss"]
            for name, color in zip(terms, SERIES):
                (self.loss_lines[name],) = ax_loss.plot(
                    [], [], color=color, linewidth=1.5, label=LOSS_LABELS.get(name, name)
                )
            ax_loss.legend(
                loc="lower left",
                bbox_to_anchor=(0, 1.0),
                ncol=len(self.loss_lines),
                frameon=False,
                fontsize=9,
                borderaxespad=0.2,
                handlelength=1.5,
                columnspacing=1.0,
            )
        if phase == 1 and self.lbfgs_start is None:
            self.lbfgs_start = iteration
            self._mark_lbfgs_start(iteration)

        for name, line in self.loss_lines.items():
            line.set_data(self.iterations, self.losses[name])
        self.error_line.set_data(self.iterations, self.errors)
        self.error_text.set_text(f"{100 * error:.2f} %" if np.isfinite(error) else "")
        self.loss_text.set_text(f"{self.losses['loss'][-1]:.2e}")  # current total loss
        for name, line in self.param_lines.items():
            line.set_data(self.iterations, self.params[name])
        if self.learned:
            # legend: "D = 0.000503 (true 0.0005)"; title line: "D +0.60 %" (deviation from the true value)
            for text, name in zip(self.param_legend.get_texts(), self.learned):
                learned_value = self.params[name][-1] * self.true_values[name]
                text.set_text(f"{name} = {learned_value:.3g}  (true {self.true_values[name]:.3g})")
            self.param_text.set_text(
                "   ".join(f"{name} {100 * (self.params[name][-1] - 1):+.2f} %" for name in self.learned)
            )
        for ax in self.axes:
            ax.relim()
            ax.autoscale_view(scalex=False)
            if ax is not self.axes[0] and ax is not self.axes[1]:  # parameter panel: always show 1
                low, high = ax.get_ylim()
                ax.set_ylim(min(low, 0.8), max(high, 1.25))
            ax.set_xlim(0, max(iteration, self.every) * 1.03)  # x always from 0 to the current iteration

        if draw and self.interactive:
            self.fig.canvas.draw_idle()
            plt.pause(0.001)  # let the GUI process the redraw

    def prepare_replay(self, error_recorded: bool) -> None:
        """Set-up for plot_training.py: no point markers (too many points) and, if no error curve
        was recorded, a note instead of an empty error panel."""
        for line in [self.error_line, *self.param_lines.values()]:
            line.set_marker("")
        if not error_recorded:
            ax = self.axes[1]
            ax.set_yscale("linear")
            ax.set_yticks([])
            ax.grid(False)
            ax.text(0.5, 0.5, "error curve not recorded\n(only saved for runs trained with --live)",
                    transform=ax.transAxes, ha="center", va="center", fontsize=10, color=INK_MUTED)  # fmt: skip

    def arrays(self) -> dict:
        """Recorded error curve, stored in the result file so that plot_training.py can rebuild this figure."""
        return {
            "monitor_iteration": np.array(self.iterations),
            "monitor_error": np.array(self.errors),
            "monitor_elapsed": np.array(self.elapsed),
        }

    def finish(self, close: bool = False) -> None:
        """Keep the live window open until it is closed, or close it at once with close=True
        (used by --live_close, so that batch runs continue). Without a GUI backend it returns at once."""
        if close:
            plt.close(self.fig)
        elif self.interactive and plt.get_backend().lower() != "agg":
            print("Close the live window to exit.")
            plt.ioff()
            plt.show()
