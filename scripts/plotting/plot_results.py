"""Static figure for a training result: prediction, slices (exact vs. prediction) and training curves.

Layout follows the plotting block of the repo examples (Burgers.py): heatmap of u(t, x) with the
training points on top, three time slices, plus the loss, the relative L2 error at each time t and,
for discovery, the relative error of the learned parameters (learned vs. true value in the title and legend).
Plain matplotlib is used instead of Utilities/plotting.py, which requires a LaTeX installation.

Usage:
    uv run scripts/plotting/plot_results.py results/solution_sample0_seed1234.npz
Output:
    figures/{result name}.png
"""

import argparse
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from mpl_toolkits.axes_grid1 import make_axes_locatable

ROOT = Path(__file__).resolve().parent.parent.parent  # scripts/plotting/ -> project root


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result", help="results/*.npz written by train_solution.py or train_discovery.py")
    args = parser.parse_args()

    result = np.load(args.result)
    mode = str(result["mode"])
    x, t, u_ref, u_pred = result["x"], result["t"], result["u_ref"], result["u_pred"]  # u_*: (n_t, n_x)
    X_train = result["X_train"]  # columns: x, t [s]

    fig = plt.figure(figsize=(11, 10))

    ####### Row 0: u(t,x) ##################
    gs0 = gridspec.GridSpec(1, 1)
    gs0.update(top=0.95, bottom=0.68, left=0.1, right=0.9)
    ax = plt.subplot(gs0[:, :])

    image = ax.imshow(
        u_pred.T,
        interpolation="nearest",
        cmap="rainbow",
        extent=[t.min(), t.max(), x.max(), x.min()],  # depth x pointing downwards
        origin="upper",
        aspect="auto",
        vmin=0,
        vmax=1,
    )
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    fig.colorbar(image, cax=cax)

    ax.plot(
        X_train[:, 1],
        X_train[:, 0],
        "kx",
        label="Data (%d points)" % X_train.shape[0],
        markersize=3,
        alpha=0.6,
        clip_on=False,
    )

    n = len(t) - 1
    idx = [n // 4, n // 2, 3 * n // 4]  # t = 0.25, 0.50, 0.75 T, as in the repo
    line = np.linspace(x.min(), x.max(), 2)[:, None]
    for i in idx:
        ax.plot(t[i] * np.ones((2, 1)), line, "w-", linewidth=1)

    ax.set_xlabel("time $t$ [s]")
    ax.set_ylabel("depth $x$ [m]")
    ax.legend(frameon=True, framealpha=0.9, edgecolor="none", loc="lower right")  # white box: readable over data
    title = (
        f"Prediction u(t,x) ({mode}, sample {int(result['sample'])}, seed {int(result['seed'])}), "
        f"relative $L_2$ error {100 * float(result['error_u']):.2f} %"
    )
    if mode == "discovery":
        learned = [
            f"{n} = {float(result['final_' + n]):.4g} (true {float(result['true_' + n]):.4g}, "
            f"error {float(result['error_' + n]):.2f} %)"
            for n in map(str, result["learn"])
        ]
        title += f"\nlearned, {float(result['noise']) * 100:g} % noise: " + ",  ".join(learned)
    ax.set_title(title, fontsize=10)

    ####### Row 1: u(t,x) slices ##################
    gs1 = gridspec.GridSpec(1, 3)
    gs1.update(top=0.60, bottom=0.36, left=0.08, right=0.95, wspace=0.35)
    for j, i in enumerate(idx):
        ax = plt.subplot(gs1[0, j])
        ax.plot(x, u_ref[i, :], "b-", linewidth=2, label="u_ref")
        ax.plot(x, u_pred[i, :], "r--", linewidth=2, label="Prediction")
        ax.set_xlabel("depth $x$ [m]")
        ax.set_ylabel("$u(t,x)$")
        ax.set_title(f"$t = {t[i]:.0f}$ s", fontsize=10)
        ax.set_xlim([0, 1])
        ax.set_ylim([-0.05, 1.05])
        if j == 1:
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=False)

    ####### Row 2: training curves ##################
    iteration, phase = result["history_iteration"], result["history_phase"]  # phase 0 = Adam, 1 = L-BFGS-B
    n_panels = 3 if mode == "discovery" else 2  # loss | parameter error | L2 error over t
    gs2 = gridspec.GridSpec(1, n_panels)
    gs2.update(top=0.20, bottom=0.05, left=0.08, right=0.95, wspace=0.35)

    ax = plt.subplot(gs2[0, 0])
    loss_names = ("loss", "initial", "boundary", "data", "physics")  # total loss and its terms
    for name in [n for n in loss_names if f"history_{n}" in result.files]:
        ax.semilogy(iteration, result[f"history_{name}"], label=name, linewidth=2 if name == "loss" else 1)
    if (phase == 1).any():
        ax.axvline(iteration[phase == 1][0], color="gray", linestyle=":", label="Adam -> L-BFGS-B")
    ax.set_xlabel("iteration")
    ax.set_ylabel("loss")
    ax.set_title("training loss", fontsize=9)
    ax.legend(frameon=False, fontsize=8)

    if mode == "discovery":
        ax = plt.subplot(gs2[0, 1])
        for name in [str(n) for n in result["learn"]]:
            true = float(result[f"true_{name}"])
            learned = float(result[f"final_{name}"])
            label = f"{name} = {learned:.3g} (true {true:.3g})"  # full values and errors: main title
            relative_error = np.maximum(np.abs(result[f"history_{name}"] - true) / true, 1e-6)
            ax.semilogy(iteration, relative_error, label=label)
        if (phase == 1).any():
            ax.axvline(iteration[phase == 1][0], color="gray", linestyle=":")
        ax.yaxis.set_major_locator(LogLocator(base=10))  # spans several decades: one tick per decade
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:g} %"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel("|learned - true| / true")
        ax.set_title("relative error of the learned parameters", fontsize=9)
        ax.set_xlabel("iteration")
        ax.legend(frameon=True, framealpha=0.9, edgecolor="none", fontsize=7)

    # relative L2 error of the trained network at each simulation time t (solution and discovery)
    ax = plt.subplot(gs2[0, -1])
    ax.plot(t, np.linalg.norm(u_ref - u_pred, axis=1) / np.linalg.norm(u_ref, axis=1), "k-")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:g} %"))
    ax.set_ylabel("relative $L_2$ error")
    ax.set_xlabel("simulation time $t$ [s]")
    ax.set_title("error of the trained PINN at each time $t$", fontsize=9)

    out = ROOT / "figures" / f"{Path(args.result).stem}.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
