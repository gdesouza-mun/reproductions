"""Video visualization of synchronizing molecular clocks."""

import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.patches import Circle, ConnectionPatch


def _normalize_events(exchange_history, n_steps, n_clocks):
    """Turn exchange_history into, per step, a list of (src, dst) arrow pairs.

    Convention: "Forward"  -> arrow from higher_index to lower_index
                "Backward" -> arrow from lower_index to higher_index
    """
    events = [[] for _ in range(n_steps)]
    if exchange_history is None:
        return events
    for s, step_events in enumerate(exchange_history):
        if s >= n_steps:
            break
        for lo, hi, direction in step_events:
            lo, hi = int(lo), int(hi)
            if not (0 <= lo < n_clocks and 0 <= hi < n_clocks):
                raise ValueError(f"step {s}: clock index out of range ({lo}, {hi})")
            d = str(direction).strip().lower()
            if d == "forward":
                events[s].append((hi, lo))
            elif d == "backward":
                events[s].append((lo, hi))
            else:
                raise ValueError(f"step {s}: direction must be 'Forward' or 'Backward', got {direction!r}")
    return events


def _progress(i, total, width=30):
    frac = (i + 1) / total
    filled = int(width * frac)
    bar = "█" * filled + "░" * (width - filled)
    sys.stdout.write(f"\r|{bar}| {100 * frac:5.1f}%")
    sys.stdout.flush()
    if i + 1 == total:
        sys.stdout.write("\n")


def animate_clocks(
    n_clocks,
    grid,
    angle_states,
    exchange_history=None,
    filename="clocks.mp4",
    fps=30,
    frame_stride=1,
    title="Molecular clocks",
    show_order_parameter=True,
    cell_size=1.6,
    arrow_shrink=34,
    dpi=120,
):
    """Render a video of clocks evolving on a grid.

    Parameters
    ----------
    n_clocks : number of clocks (must equal rows * cols).
    grid : (rows, cols).
    angle_states : array (n_steps, n_clocks), phase of each clock in radians.
        Drawn clock-style: angle 0 at 12 o'clock, increasing clockwise.
    exchange_history : optional, one entry per step; each entry is a list of
        (lower_index, higher_index, direction) with direction "Forward" or
        "Backward". Forward draws an arrow higher -> lower, Backward lower -> higher.
    filename : ".mp4" (needs ffmpeg) or ".gif" (needs only Pillow).
    fps : frames per second of the output.
    frame_stride : render every `frame_stride`-th step. Exchanges that happened
        in the skipped steps are still drawn on the rendered frame.
    show_order_parameter : add a panel with r(t) = |mean(exp(i*phi))|.
    arrow_shrink : arrow offset from clock centers, in points.
    """
    rows, cols = grid
    angles = np.asarray(angle_states, dtype=float)
    if angles.ndim != 2 or angles.shape[1] != n_clocks:
        raise ValueError(f"angle_states must have shape (n_steps, {n_clocks}), got {angles.shape}")
    if rows * cols != n_clocks:
        raise ValueError(f"grid {grid} does not hold {n_clocks} clocks")
    n_steps = angles.shape[0]
    events = _normalize_events(exchange_history, n_steps, n_clocks)
    frames = list(range(0, n_steps, max(1, int(frame_stride))))
    r_of_t = np.abs(np.exp(1j * angles).mean(axis=1))

    # ---- figure layout -------------------------------------------------
    extra = 2.8 if show_order_parameter else 0.0
    fig = plt.figure(figsize=(cols * cell_size + extra * cell_size, rows * cell_size + 0.9))
    ratios = [1] * cols + ([0.6, 2.6] if show_order_parameter else [])
    gs = fig.add_gridspec(
        rows, cols + (2 if show_order_parameter else 0), width_ratios=ratios,
        left=0.02, right=0.97, top=0.88, bottom=0.12, wspace=0.12, hspace=0.25,
    )
    title_text = fig.suptitle(title, fontsize=14, fontweight="bold", x=0.02, ha="left")

    # ---- clock faces ---------------------------------------------------
    axes, hands, dots, rims = [], [], [], []
    for i in range(n_clocks):
        ax = fig.add_subplot(gs[i // cols, i % cols])
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-1.3, 1.3)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(str(i), fontsize=9, color="0.4", pad=1)
        rim = Circle((0, 0), 1, fill=False, ec="0.65", lw=1.5)
        ax.add_patch(rim)
        for k in range(12):
            a = 2 * np.pi * k / 12
            ax.plot([0.88 * np.sin(a), np.sin(a)], [0.88 * np.cos(a), np.cos(a)],
                    color="0.75", lw=1)
        (hand,) = ax.plot([0, 0], [0, 1], lw=3, solid_capstyle="round")
        (dot,) = ax.plot([0], [1], "o", ms=9)
        axes.append(ax)
        hands.append(hand)
        dots.append(dot)
        rims.append(rim)

    # ---- order parameter panel ----------------------------------------
    if show_order_parameter:
        rax = fig.add_subplot(gs[:, cols + 1])
        rax.plot(np.arange(n_steps), r_of_t, color="#0072B2", lw=1.8)
        (r_marker,) = rax.plot([0], [r_of_t[0]], "o", color="#D55E00", ms=8)
        r_line = rax.axvline(0, color="#D55E00", lw=1, alpha=0.5)
        rax.set_ylim(0, 1.05)
        rax.set_xlim(0, max(1, n_steps - 1))
        rax.set_xlabel("step")
        rax.set_ylabel("order parameter r")
        rax.grid(alpha=0.25)
        for side in ("top", "right"):
            rax.spines[side].set_visible(False)

    arrows = []

    def update(f):
        idx = frames[f]
        # clear arrows from the previous frame
        while arrows:
            arrows.pop().remove()
        for rim in rims:
            rim.set_edgecolor("0.65")
            rim.set_linewidth(1.5)

        for i in range(n_clocks):
            th = angles[idx, i]
            x, y = np.sin(th), np.cos(th)
            color = plt.cm.hsv((th % (2 * np.pi)) / (2 * np.pi))
            hands[i].set_data([0, x], [0, y])
            hands[i].set_color(color)
            dots[i].set_data([x], [y])
            dots[i].set_color(color)

        # exchanges since the previous rendered frame (all of them if stride=1)
        lo_step = idx if f == 0 else frames[f - 1] + 1
        for s in range(lo_step, idx + 1):
            for src, dst in events[s]:
                con = ConnectionPatch(
                    xyA=(0, 0), coordsA="data", axesA=axes[src],
                    xyB=(0, 0), coordsB="data", axesB=axes[dst],
                    arrowstyle="-|>", mutation_scale=18, lw=2, color="k",
                    shrinkA=arrow_shrink, shrinkB=arrow_shrink,
                    connectionstyle="arc3,rad=0.15", zorder=10,
                )
                fig.add_artist(con)
                arrows.append(con)
                for j in (src, dst):
                    rims[j].set_edgecolor("k")
                    rims[j].set_linewidth(3)

        if show_order_parameter:
            r_marker.set_data([idx], [r_of_t[idx]])
            r_line.set_xdata([idx, idx])
        title_text.set_text(f"{title}   |   step {idx}   |   r = {r_of_t[idx]:.2f}")

    anim = animation.FuncAnimation(fig, update, frames=len(frames), blit=False)

    if filename.lower().endswith(".gif"):
        writer = animation.PillowWriter(fps=fps)
    else:
        if not animation.writers.is_available("ffmpeg"):
            plt.close(fig)
            raise RuntimeError(
                "ffmpeg not found. Install it (e.g. `conda install ffmpeg` or "
                "`brew install ffmpeg`), or use a .gif filename."
            )
        writer = animation.FFMpegWriter(fps=fps)

    anim.save(filename, writer=writer, dpi=dpi, progress_callback=_progress)
    plt.close(fig)
    return filename


if __name__ == "__main__":
    # Smoke test with fake data: 16 clocks drifting together, with a few exchanges.
    rng = np.random.default_rng(0)
    n, steps = 16, 120
    base = np.linspace(0, 4 * np.pi, steps)[:, None]
    spread = np.linspace(2.5, 0.2, steps)[:, None]
    ang = base + spread * rng.uniform(-np.pi, np.pi, size=(1, n))
    hist = [[(int(a), int(a) + 1, "Forward" if rng.random() < 0.5 else "Backward")
             for a in rng.integers(0, n - 1, size=rng.integers(0, 3))]
            for _ in range(steps)]
    animate_clocks(n, (4, 4), ang, hist, filename="clocks_test.gif", fps=15, frame_stride=2)
