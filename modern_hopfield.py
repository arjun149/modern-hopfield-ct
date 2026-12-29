"""Energy and gradient-flow dynamics for a modern Hopfield associative memory."""

from __future__ import annotations

import numpy as np


class ContinuousModernHopfield:
    def __init__(self, memories: np.ndarray, beta: float = 4.0, tau: float = 1.0):
        memories = np.asarray(memories, dtype=float)
        if memories.ndim != 2 or memories.shape[0] < 1 or memories.shape[1] < 1:
            raise ValueError("memories must be a non-empty (n_memories, dimension) array")
        if not np.all(np.isfinite(memories)):
            raise ValueError("memories must contain only finite values")
        if beta <= 0 or tau <= 0:
            raise ValueError("beta and tau must be positive")
        self.memories = memories
        self.beta = float(beta)
        self.tau = float(tau)

    @property
    def dimension(self) -> int:
        return self.memories.shape[1]

    def _logits(self, state: np.ndarray) -> np.ndarray:
        state = np.asarray(state, dtype=float)
        if state.shape[-1] != self.dimension:
            raise ValueError(f"last state dimension must be {self.dimension}")
        return self.beta * np.matmul(state, self.memories.T)

    def attention(self, state: np.ndarray) -> np.ndarray:
        logits = self._logits(state)
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exp_logits = np.exp(shifted)
        return exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)

    def energy(self, state: np.ndarray) -> np.ndarray:
        state = np.asarray(state, dtype=float)
        logits = self._logits(state)
        maximum = np.max(logits, axis=-1)
        log_partition = maximum + np.log(
            np.sum(np.exp(logits - np.expand_dims(maximum, axis=-1)), axis=-1)
        )
        return 0.5 * np.sum(state * state, axis=-1) - log_partition / self.beta

    def velocity(self, state: np.ndarray) -> np.ndarray:
        state = np.asarray(state, dtype=float)
        weights = self.attention(state)
        attended_memory = np.matmul(weights, self.memories)
        return (attended_memory - state) / self.tau

    def integrate(self, initial_state: np.ndarray, dt: float = 0.02, steps: int = 500) -> np.ndarray:
        state = np.asarray(initial_state, dtype=float)
        if state.shape != (self.dimension,):
            raise ValueError(f"initial_state must have shape ({self.dimension},)")
        if dt <= 0 or steps < 1:
            raise ValueError("dt must be positive and steps must be at least 1")

        trajectory = np.empty((steps + 1, self.dimension), dtype=float)
        trajectory[0] = state
        for index in range(steps):
            k1 = self.velocity(state)
            k2 = self.velocity(state + 0.5 * dt * k1)
            k3 = self.velocity(state + 0.5 * dt * k2)
            k4 = self.velocity(state + dt * k3)
            state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            trajectory[index + 1] = state
        return trajectory
