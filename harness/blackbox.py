"""Непрерывные задачи: базовые функции, чёрный ящик со сдвигом/поворотом/шумом,
счётчик вызовов и логирование кривой сходимости (для anytime-метрики)."""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- Базовые функции
# У всех глобальный минимум = 0 в точке x = 0 (в своих штатных границах).

def sphere(x: np.ndarray) -> float:
    return float(np.sum(x * x))


def rosenbrock(x: np.ndarray) -> float:
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))


def rastrigin(x: np.ndarray) -> float:
    return float(10.0 * len(x) + np.sum(x * x - 10.0 * np.cos(2.0 * np.pi * x)))


def ackley(x: np.ndarray) -> float:
    n = len(x)
    s1 = np.sum(x * x)
    s2 = np.sum(np.cos(2.0 * np.pi * x))
    return float(-20.0 * np.exp(-0.2 * np.sqrt(s1 / n))
                 - np.exp(s2 / n) + 20.0 + np.e)


def levy(x: np.ndarray) -> float:
    """Леви (центрированная): минимум 0 в x=0, неотрицательна всюду.
    NB: классический Швефель не подходит — у него более глубокие минимумы
    за пределами штатной области, зазор до 'оптимума' ломается."""
    w = 1.0 + x / 4.0
    term1 = np.sin(np.pi * w[0]) ** 2
    term3 = (w[-1] - 1.0) ** 2 * (1.0 + np.sin(2.0 * np.pi * w[-1]) ** 2)
    mid = np.sum((w[:-1] - 1.0) ** 2 * (1.0 + 10.0 * np.sin(np.pi * w[:-1] + 1.0) ** 2))
    return float(term1 + mid + term3)


def griewank(x: np.ndarray) -> float:
    i = np.arange(1, len(x) + 1)
    return float(np.sum(x * x) / 4000.0 - np.prod(np.cos(x / np.sqrt(i))) + 1.0)


def step_plateau(x: np.ndarray) -> float:
    """Кусочно-постоянная 'лестница': градиентные методы бессильны, плато."""
    return float(np.sum(np.floor(x + 0.5) ** 2))


BASE_FUNCTIONS = {
    "sphere": (sphere, (-100.0, 100.0)),
    "rosenbrock": (rosenbrock, (-30.0, 30.0)),
    "rastrigin": (rastrigin, (-5.12, 5.12)),
    "ackley": (ackley, (-32.768, 32.768)),
    "levy": (levy, (-10.0, 10.0)),
    "griewank": (griewank, (-600.0, 600.0)),
    "step_plateau": (step_plateau, (-100.0, 100.0)),
}


class BudgetExceeded(Exception):
    """Агент израсходовал все вызовы функции."""


class BlackBox:
    """f(x) = base(rotation @ (x - shift)) + noise.

    Агенту видны только: dim, bounds, остаток бюджета и значения f(x).
    Истинный оптимум (точка shift, значение уровня шума ~0) знает только харнесс.
    """

    def __init__(self, base_name: str, dim: int, seed: int,
                 budget: int = 10_000, noise_sigma: float = 0.0,
                 rotate: bool = True):
        if base_name not in BASE_FUNCTIONS:
            raise ValueError(f"unknown base function: {base_name}")
        self.base_name = base_name
        self.base_fn, self.bounds = BASE_FUNCTIONS[base_name]
        self.dim = dim
        self.budget = budget
        self.calls = 0
        self.noise_sigma = noise_sigma

        rng = np.random.default_rng(seed)
        span = self.bounds[1] - self.bounds[0]
        # Сдвиг внутри области (с отступом от границ)
        self.shift = rng.uniform(self.bounds[0] + 0.1 * span,
                                 self.bounds[1] - 0.1 * span, size=dim)
        # Случайный поворот: ортогональная матрица из QR разложения гауссовой
        if rotate:
            q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
            q *= np.sign(np.diag(r))  # единообразие
            self.rotation = q
        else:
            self.rotation = np.eye(dim)

        self._f_opt = self.base_fn(np.zeros(dim))  # = 0 для всех базовых
        self._best = np.inf
        # история: (номер вызова, лучшее найденное значение) — для anytime-метрики
        self.history: list[tuple[int, float]] = []

    @property
    def f_opt(self) -> float:
        return self._f_opt

    @property
    def x_opt(self) -> np.ndarray:
        return self.shift.copy()

    @property
    def remaining(self) -> int:
        return self.budget - self.calls

    @property
    def best(self) -> float:
        return self._best

    def __call__(self, x) -> float:
        if self.calls >= self.budget:
            raise BudgetExceeded(
                f"budget {self.budget} exhausted for {self.base_name}")
        x = np.asarray(x, dtype=float)
        if x.shape != (self.dim,):
            raise ValueError(f"expected shape ({self.dim},), got {x.shape}")
        if not np.all(np.isfinite(x)):
            raise ValueError("x contains NaN/inf")
        self.calls += 1
        y = self.rotation @ (x - self.shift)
        v = self.base_fn(y)
        if self.noise_sigma > 0:
            # Детерминированный шум: привязан к точке, а не к вызову.
            # Иначе агент может спамить вызовы в одной точке и ждать
            # удачного шумового выброса.
            h = int.from_bytes(
                __import__("hashlib").blake2b(x.tobytes(), digest_size=8).digest(),
                "little")
            v += float(np.random.default_rng(h).normal(0.0, self.noise_sigma))
        if v < self._best:
            self._best = v
        self.history.append((self.calls, self._best))
        return v

    def gap(self, value: float | None = None) -> float:
        """Зазор до истинного оптимума (>= 0)."""
        v = self._best if value is None else value
        return max(float(v) - self._f_opt, 0.0)
