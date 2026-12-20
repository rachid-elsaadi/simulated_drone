"""Simple wind / gust disturbance model (mean wind + Ornstein-Uhlenbeck gusts).

Kept deliberately simple in Sprint 1; Sprint 3 (AI disturbance handling) will reuse it.
"""
import numpy as np


class WindModel:
    def __init__(self, mean=(0.0, 0.0, 0.0), gust_std=0.0, gust_tau=2.0, seed=1):
        self.mean = np.array(mean, dtype=float)
        self.gust_std = float(gust_std)
        self.gust_tau = float(gust_tau)
        self.rng = np.random.default_rng(seed)
        self.gust = np.zeros(3)

    def step(self, dt: float) -> np.ndarray:
        if self.gust_std > 0:
            a = np.exp(-dt / self.gust_tau)
            noise = self.rng.standard_normal(3) * self.gust_std * np.sqrt(1 - a * a)
            noise[2] *= 0.3  # vertical gusts are weaker
            self.gust = a * self.gust + noise
        return self.mean + self.gust


class NoWind(WindModel):
    def __init__(self):
        super().__init__()
