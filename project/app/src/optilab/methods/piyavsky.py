"""Метод ломаных (метод Пиявского) — глобальная минимизация липшицевой функции на [a, b].

Для липшицевой функции |f(x) - f(y)| <= L|x - y| на каждом отрезке [x_i, x_{i+1}]
между испытаниями функция не ниже «зуба» ломаной

    phi_i(x) = max(f_i - L(x - x_i), f_{i+1} - L(x_{i+1} - x)).

Нижняя вершина зуба — пересечение двух прямых:

    x*_i = (x_i + x_{i+1}) / 2 + (f_i - f_{i+1}) / (2L),
    p*_i = (f_i + f_{i+1}) / 2 - L (x_{i+1} - x_i) / 2.

На каждой итерации выбирается вершина с наименьшим p*, в ней вычисляется f, и зуб
заменяется двумя новыми. Минимальная из вершин — нижняя оценка глобального минимума,
поэтому остановка по условию  f_best - min p* <= eps  гарантирует точность eps
(при верном L). Значения на мелкой сетке НЕ используются.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class PiyavskyResult:
    x: float
    f: float
    lower_bound: float
    nit: int
    nfev: int
    time: float
    L: float
    points: np.ndarray          # все точки испытаний, по возрастанию x
    values: np.ndarray
    order: list[float]          # точки в порядке испытаний
    gap_history: list[float]    # f_best - min p* по итерациям
    snapshots: list[dict] = field(default_factory=list)  # для пошаговой анимации
    message: str = ""

    def vertices(self, L: float | None = None):
        return lower_vertices(self.points, self.values, L or self.L)

    def polyline(self, L: float | None = None):
        """Вершины итоговой ломаной: (x_0, f_0), (x*_0, p*_0), (x_1, f_1), ..."""
        return polyline_points(self.points, self.values, L or self.L)


def lower_vertices(xs: np.ndarray, fs: np.ndarray, L: float):
    x0, x1, f0, f1 = xs[:-1], xs[1:], fs[:-1], fs[1:]
    xv = 0.5 * (x0 + x1) + (f0 - f1) / (2 * L)
    pv = 0.5 * (f0 + f1) - 0.5 * L * (x1 - x0)
    return xv, pv


def polyline_points(xs, fs, L):
    xv, pv = lower_vertices(xs, fs, L)
    px = np.empty(2 * len(xs) - 1)
    py = np.empty_like(px)
    px[0::2], py[0::2] = xs, fs
    px[1::2], py[1::2] = xv, pv
    return px, py


def piyavsky(f, a: float, b: float, eps: float = 0.01, L: float | None = None,
             r: float = 2.0, max_iter: int = 10_000, maximize: bool = False,
             keep_snapshots: int = 400, n_init: int = 5) -> PiyavskyResult:
    """f — функция одного аргумента; L — константа Липшица. Если L не задана,
    используется адаптивная оценка L = r * max|f_{i+1} - f_i| / (x_{i+1} - x_i)
    по уже проведённым испытаниям (r > 1 — коэффициент надёжности)."""
    if not a < b:
        raise ValueError("Должно быть a < b")
    if eps <= 0:
        raise ValueError("Точность eps должна быть положительной")
    sign = -1.0 if maximize else 1.0
    t0 = time.perf_counter()
    g = (lambda x: sign * float(f(x)))
    adaptive = L is None
    # При адаптивной оценке L нужны хотя бы несколько стартовых испытаний: по двум
    # концам отрезка (например, при f(a) = f(b)) наклон оценить нельзя.
    xs = np.linspace(a, b, n_init if adaptive else 2)
    fs = np.array([g(x) for x in xs])
    order = list(map(float, xs))
    gaps, snaps = [], []
    nit = 0
    msg = "Достигнута точность eps"
    cur_L = L if L is not None else 1.0
    while True:
        if adaptive:
            slopes = np.abs(np.diff(fs)) / np.diff(xs)
            m = float(slopes.max()) if slopes.size else 0.0
            cur_L = r * m if m > 1e-12 else 1e-6 + 1e-6 * abs(fs).max()
        xv, pv = lower_vertices(xs, fs, cur_L)
        k = int(np.argmin(pv))
        best = float(fs.min())
        gap = best - float(pv[k])
        gaps.append(gap)
        if len(snaps) < keep_snapshots:
            snaps.append({"xs": xs.copy(), "fs": fs.copy(), "L": cur_L, "next": float(xv[k]),
                          "lb": float(pv[k]), "best": best})
        if gap <= eps:
            break
        if nit >= max_iter:
            msg = "Достигнуто максимальное число итераций"
            break
        x_new = float(np.clip(xv[k], xs[k], xs[k + 1]))
        if xs[k + 1] - xs[k] < 1e-13:
            msg = "Отрезок стал меньше машинной точности"
            break
        f_new = g(x_new)
        xs = np.insert(xs, k + 1, x_new)
        fs = np.insert(fs, k + 1, f_new)
        order.append(x_new)
        nit += 1
    xv, pv = lower_vertices(xs, fs, cur_L)
    i = int(np.argmin(fs))
    return PiyavskyResult(
        x=float(xs[i]), f=sign * float(fs[i]), lower_bound=sign * float(pv.min()),
        nit=nit, nfev=len(order), time=time.perf_counter() - t0, L=cur_L,
        points=xs, values=sign * fs, order=order, gap_history=gaps, snapshots=snaps,
        message=msg,
    )


def golden_section(f, a: float, b: float, eps: float = 1e-6, max_iter: int = 500):
    """Метод золотого сечения (для унимодальных функций). Возвращает
    (x, f(x), число итераций, список отрезков [a_k, b_k])."""
    phi = (np.sqrt(5) - 1) / 2
    x1, x2 = b - phi * (b - a), a + phi * (b - a)
    f1, f2 = f(x1), f(x2)
    hist = [(a, b)]
    it = 0
    while b - a > eps and it < max_iter:
        if f1 <= f2:
            b, x2, f2 = x2, x1, f1
            x1 = b - phi * (b - a)
            f1 = f(x1)
        else:
            a, x1, f1 = x1, x2, f2
            x2 = a + phi * (b - a)
            f2 = f(x2)
        hist.append((a, b))
        it += 1
    x = 0.5 * (a + b)
    return x, float(f(x)), it, hist
