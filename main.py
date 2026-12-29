from __future__ import annotations

import argparse

import numpy as np

from src.modern_hopfield import ContinuousModernHopfield
from src.visualize import plot_energy_basins


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot continuous-time modern Hopfield energy basins")
    parser.add_argument("--beta", type=float, default=4.0, help="inverse-temperature / attention sharpness")
    parser.add_argument("--tau", type=float, default=1.0, help="continuous-time scale")
    parser.add_argument("--dt", type=float, default=0.02, help="Runge–Kutta integration time step")
    parser.add_argument("--steps", type=int, default=500, help="integration steps per trajectory")
    parser.add_argument("--output", default="outputs/energy_basins.png", help="plot output path")
    parser.add_argument("--show", action="store_true", help="show the plot after saving it")
    args = parser.parse_args()

    memories = np.array([
        [-1.0, -1.0],
        [-1.0, 1.0],
        [1.0, -1.0],
        [1.0, 1.0],
    ])
    model = ContinuousModernHopfield(memories, beta=args.beta, tau=args.tau)
    output_path = plot_energy_basins(model, args.output, dt=args.dt, steps=args.steps, show=args.show)
    print(f"Saved energy basin visualization to {output_path}")


if __name__ == "__main__":
    main()
