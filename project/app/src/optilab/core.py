"""Общие структуры: задача, результат, счётчик вычислений целевой функции.

Все методы проекта имеют одинаковый интерфейс:

    result = method(problem, max_evals=..., seed=..., **params)

и возвращают объект Result. Это позволяет сравнивать методы при одинаковом
бюджете вычислений функции (честное сравнение).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class Problem:
    """Задача минимизации f(x) на прямоугольнике bounds = [[lo_1, hi_1], ...]."""

    f: Callable[[np.ndarray], float]
    bounds: np.ndarray
    name: str = "f"
    x_opt: np.ndarray | None = None
    f_opt: float | None = None
    grad: Callable[[np.ndarray], np.ndarray] | None = None

    def __post_init__(self):
        self.bounds = np.asarray(self.bounds, dtype=float)
        if self.bounds.ndim != 2 or self.bounds.shape[1] != 2:
            raise ValueError("bounds должен иметь форму (d, 2)")
        if np.any(self.bounds[:, 0] >= self.bounds[:, 1]):
            raise ValueError("Нижняя граница должна быть меньше верхней")

    @property
    def dim(self) -> int:
        return self.bounds.shape[0]

    @property
    def lo(self) -> np.ndarray:
        return self.bounds[:, 0]

    @property
    def hi(self) -> np.ndarray:
        return self.bounds[:, 1]

    @property
    def width(self) -> np.ndarray:
        return self.bounds[:, 1] - self.bounds[:, 0]

    def clip(self, x: np.ndarray) -> np.ndarray:
        return np.clip(x, self.lo, self.hi)

    def reflect(self, x: np.ndarray) -> np.ndarray:
        """Отражение от границ (лучше, чем обрезка, не «прилипает» к краю)."""
        lo, hi = self.lo, self.hi
        w = hi - lo
        y = np.mod(x - lo, 2 * w)
        y = np.where(y > w, 2 * w - y, y)
        return lo + y

    def random(self, rng: np.random.Generator, n: int | None = None) -> np.ndarray:
        if n is None:
            return self.lo + rng.random(self.dim) * self.width
        return self.lo + rng.random((n, self.dim)) * self.width


@dataclass
class Result:
    method: str
    x: np.ndarray
    f: float
    nfev: int
    nit: int
    time: float
    history_f: list[float] = field(default_factory=list)   # лучшее f после итерации
    history_nfev: list[int] = field(default_factory=list)  # nfev после итерации
    trajectory: list[np.ndarray] = field(default_factory=list)  # лучшая точка
    snapshots: list[np.ndarray] = field(default_factory=list)   # популяции / симплексы
    message: str = ""
    extra: dict = field(default_factory=dict)

    def summary(self) -> str:
        x = np.array2string(np.asarray(self.x), precision=5, separator=", ")
        return (f"{self.method}: f = {self.f:.6g}, x = {x}, вычислений f: {self.nfev}, "
                f"итераций: {self.nit}, время: {self.time * 1000:.1f} мс")


class Tracker:
    """Обёртка над целевой функцией: считает вычисления и запоминает лучшую точку."""

    def __init__(self, problem: Problem, max_evals: int, snapshot_every: int = 1,
                 max_snapshots: int = 300):
        self.problem = problem
        self.max_evals = int(max_evals)
        self.nfev = 0
        self.best_x = None
        self.best_f = np.inf
        self.history_f: list[float] = []
        self.history_nfev: list[int] = []
        self.trajectory: list[np.ndarray] = []
        self.snapshots: list[np.ndarray] = []
        self.snapshot_every = max(1, snapshot_every)
        self.max_snapshots = max_snapshots
        self._iter = 0
        self.t0 = time.perf_counter()

    @property
    def exhausted(self) -> bool:
        return self.nfev >= self.max_evals

    @property
    def left(self) -> int:
        return max(0, self.max_evals - self.nfev)

    def __call__(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=float)
        if self.nfev >= self.max_evals:  # жёсткий бюджет: сверх него f не вычисляется
            return np.inf
        fx = float(self.problem.f(x))
        if not np.isfinite(fx):
            fx = np.inf
        self.nfev += 1
        if fx < self.best_f:
            self.best_f = fx
            self.best_x = x.copy()
        return fx

    def many(self, X: np.ndarray) -> np.ndarray:
        return np.array([self(x) for x in X])

    def log(self, snapshot: np.ndarray | None = None) -> None:
        """Вызывается в конце каждой итерации метода."""
        self._iter += 1
        self.history_f.append(self.best_f)
        self.history_nfev.append(self.nfev)
        if self.best_x is not None:
            self.trajectory.append(self.best_x.copy())
        if (snapshot is not None and self._iter % self.snapshot_every == 0
                and len(self.snapshots) < self.max_snapshots):
            self.snapshots.append(np.array(snapshot, dtype=float, copy=True))

    def result(self, method: str, message: str = "", **extra) -> Result:
        return Result(
            method=method,
            x=self.best_x if self.best_x is not None else np.full(self.problem.dim, np.nan),
            f=self.best_f,
            nfev=self.nfev,
            nit=self._iter,
            time=time.perf_counter() - self.t0,
            history_f=self.history_f,
            history_nfev=self.history_nfev,
            trajectory=self.trajectory,
            snapshots=self.snapshots,
            message=message or ("Исчерпан бюджет вычислений" if self.exhausted else ""),
            extra=extra,
        )


def make_rng(seed) -> np.random.Generator:
    return seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
