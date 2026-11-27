"""Small plotting helpers for exploring the molecular clock simulations."""

import matplotlib.pyplot as plt
import numpy as np

import sys, time

_STYLE = {
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "-",
    "legend.frameon": False,
    "lines.linewidth": 2.0,
    "figure.dpi": 110,
    "axes.prop_cycle": plt.cycler(
        color=["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
    ),
}


def plot_series(
    x,
    y,
    xlabel=None,
    ylabel=None,
    title=None,
    label=None,
    ax=None,
    figsize=(8, 4.5),
    save=None,
    show=True,
    **line_kwargs,
):
    """Plot y versus x.

    Parameters
    ----------
    x, y : array-like of equal length.
    xlabel, ylabel, title : optional strings.
    label : optional legend label for this curve.
    ax : optional matplotlib Axes. Pass the same one to overlay several
         curves (e.g. r(t) for different Omega/k); a new figure is made if None.
    figsize : figure size, used only when ax is None.
    save : optional path; if given, the figure is saved there.
    show : call plt.show() at the end. Set False when overlaying curves,
           and call plt.show() yourself after the last one.
    **line_kwargs : forwarded to ax.plot (color, linestyle, alpha, ...).

    Returns
    -------
    fig, ax
    """
    x = np.asarray(x)
    y = np.asarray(y)
    if x.shape != y.shape:
        raise ValueError(f"x and y must have the same shape, got {x.shape} and {y.shape}")

    with plt.rc_context(_STYLE):
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure

        ax.plot(x, y, label=label, **line_kwargs)

        if xlabel:
            ax.set_xlabel(xlabel)
        if ylabel:
            ax.set_ylabel(ylabel)
        if title:
            ax.set_title(title, loc="left")
        if label:
            ax.legend()

        fig.tight_layout()
        if save:
            fig.savefig(save, dpi=200, bbox_inches="tight")
        if show:
            plt.show()

    return fig, ax

def progress_bar(i, total, width=30):
    frac = (i + 1) / total
    filled = int(width * frac)
    bar = "█" * filled + "░" * (width - filled)
    print(f"\r|{bar}| {100 * frac:5.1f}%", end="", flush=True)
    if i + 1 == total:
        print()  # newline once at the end so later prints start clean

if __name__ == "__main__":
    t = np.linspace(0, 10, 400)
    _, ax = plot_series(t, np.sin(t), label="sin(t)", show=False)
    plot_series(
        t, np.cos(t), xlabel="time", ylabel="value",
        title="Example", label="cos(t)", ax=ax,
    )
