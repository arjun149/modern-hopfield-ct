# Continuous-Time Modern Hopfield Network

A small, self-contained simulation of continuous-time associative memory. It uses a modern Hopfield energy with log-sum-exp interactions and evolves states by gradient flow. The included two-dimensional example plots the energy landscape, memory basins, vector field, and example retrieval trajectories.

## Model

For memories \(\xi_1,\ldots,\xi_M\), the energy is

\[
E(x)=\frac{1}{2}\|x\|_2^2-\frac{1}{\beta}\log\sum_{\mu=1}^M
\exp(\beta x^\top\xi_\mu).
\]

Its gradient-flow dynamics are

\[
\tau\dot{x}=-\nabla E(x)
=-x+\sum_{\mu=1}^M p_\mu(x)\xi_\mu,
\qquad
p_\mu(x)=\operatorname{softmax}_\mu(\beta x^\top\xi_\mu).
\]

Here \(\beta\) controls how sharply the dynamics attend to the best-matching memory, and \(\tau\) sets the time scale. The simulation uses dimensionless \(\tau=1\) and a fourth-order Runge–Kutta integrator. The energy should decrease along the exact gradient flow; a numerical trajectory can show small integration error depending on the step size.

## Run

```bash
python -m pip install -r requirements.txt
python main.py
```

This writes `outputs/energy_basins.png`. Add `--show` to open the plot interactively. Try `--beta 2` or `--beta 8` to see how the basin structure changes, or change `--dt` and `--steps` to adjust integration accuracy and duration.

The default memories are the four corners of a square in 2D. The left panel assigns each point to its highest-attention memory and overlays energy contours. The right panel shows sample continuous-time retrieval trajectories and the vector field.

## Project layout

```text
modern-hopfield-ct/
├── README.md
├── requirements.txt
├── main.py
├── src/
│   ├── __init__.py
│   ├── modern_hopfield.py
│   └── visualize.py
└── outputs/
    └── .gitkeep
```

The code is an educational 2D visualization. It demonstrates the energy and dynamics directly, without claiming that every arbitrary set of memories creates one isolated minimum per memory.
