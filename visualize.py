from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from .modern_hopfield import ContinuousModernHopfield


def plot_energy_basins(
    model: ContinuousModernHopfield,
    output_path: str | Path,
    dt: float = 0.02,
    steps: int = 500,
    show: bool = False,
) -> Path:
    if model.dimension != 2:
        raise ValueError("the basin plot requires two-dimensional memories")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    memories = model.memories
    extent = max(1.8, float(np.max(np.abs(memories))) + 0.8)
    axis = np.linspace(-extent, extent, 240)
    xx, yy = np.meshgrid(axis, axis)
    grid = np.stack((xx, yy), axis=-1)
    energy = model.energy(grid)
    basin_id = np.argmax(model.attention(grid), axis=-1)

    colors = plt.get_cmap("tab10")(np.linspace(0, 1, max(10, len(memories))))
    basin_map = ListedColormap(colors[: len(memories)])
    fig, (basins_ax, flow_ax) = plt.subplots(1, 2, figsize=(13, 5.6), constrained_layout=True)

    basins_ax.pcolormesh(xx, yy, basin_id, cmap=basin_map, shading="auto", alpha=0.28)
    levels = np.linspace(float(np.min(energy)), float(np.max(energy)), 24)
    contours = basins_ax.contour(xx, yy, energy, levels=levels, colors="#263238", linewidths=0.65)
    basins_ax.clabel(contours, inline=True, fontsize=7, fmt="%.1f")
    basins_ax.scatter(memories[:, 0], memories[:, 1], c=colors[: len(memories)], marker="*", s=190,
                      edgecolors="black", linewidths=0.7, zorder=5)
    basins_ax.set_title("Energy contours and attention basins")
    basins_ax.set_xlabel("state $x_1$")
    basins_ax.set_ylabel("state $x_2$")
    basins_ax.set_aspect("equal", adjustable="box")

    sample_axis = np.linspace(-extent, extent, 21)
    sx, sy = np.meshgrid(sample_axis, sample_axis)
    sample_states = np.stack((sx, sy), axis=-1)
    field = model.velocity(sample_states)
    flow_ax.streamplot(sample_axis, sample_axis, field[..., 0], field[..., 1], density=1.1,
                       color="#9aa0a6", linewidth=0.65, arrowsize=0.8)

    starts = [
        np.array([-1.55, -0.15]), np.array([-1.1, 1.5]), np.array([-0.15, -1.5]),
        np.array([0.15, 1.55]), np.array([1.55, 0.1]), np.array([1.2, -1.4]),
        np.array([-1.4, -1.2]), np.array([1.4, 1.3]),
    ]
    for start in starts:
        trajectory = model.integrate(start, dt=dt, steps=steps)
        flow_ax.plot(trajectory[:, 0], trajectory[:, 1], linewidth=1.7, alpha=0.9)
        flow_ax.scatter(*trajectory[0], color="white", edgecolor="#263238", s=28, zorder=4)
        flow_ax.scatter(*trajectory[-1], color="#263238", s=20, zorder=4)

    flow_ax.scatter(memories[:, 0], memories[:, 1], c=colors[: len(memories)], marker="*", s=190,
                    edgecolors="black", linewidths=0.7, zorder=5)
    flow_ax.set_title("Continuous-time retrieval flow")
    flow_ax.set_xlabel("state $x_1$")
    flow_ax.set_ylabel("state $x_2$")
    flow_ax.set_xlim(-extent, extent)
    flow_ax.set_ylim(-extent, extent)
    flow_ax.set_aspect("equal", adjustable="box")

    fig.suptitle(f"Modern Hopfield energy flow ($\\beta={model.beta:g}$, $\\tau={model.tau:g}$)")
    fig.savefig(output_path, dpi=180)
    if show:
        plt.show()
    plt.close(fig)
    return output_path
