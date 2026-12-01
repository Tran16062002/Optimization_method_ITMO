"""Метод роя частиц (PSO, Кеннеди и Эберхарт; коэффициенты сжатия Клерка).

    v_i <- w v_i + c1 r1 (p_i - x_i) + c2 r2 (g - x_i),    x_i <- x_i + v_i,

где p_i — лучшая точка частицы, g — лучшая точка роя (глобальная топология) или
лучшая среди соседей по кольцу (локальная топология, topology="ring").
Скорость ограничена v_max = vmax_frac * ширина области. Инерция w может линейно
уменьшаться от w_start до w_end.
"""
from __future__ import annotations

import numpy as np

from ..core import Problem, Result, Tracker, make_rng


def particle_swarm(problem: Problem, max_evals: int = 3000, seed=None, swarm_size: int = 30,
                   w_start: float = 0.729, w_end: float = 0.729, c1: float = 1.49445,
                   c2: float = 1.49445, vmax_frac: float = 0.2, topology: str = "global") -> Result:
    rng = make_rng(seed)
    t = Tracker(problem, max_evals)
    N, n = swarm_size, problem.dim
    X = problem.random(rng, N)
    vmax = vmax_frac * problem.width
    V = rng.uniform(-vmax, vmax, (N, n))
    F = t.many(X)
    P, PF = X.copy(), F.copy()
    t.log(snapshot=X)
    it = 0
    while not t.exhausted:
        frac = t.nfev / t.max_evals
        w = w_start + (w_end - w_start) * frac
        if topology == "ring":
            nb = np.stack([np.roll(PF, 1), PF, np.roll(PF, -1)])
            arg = np.argmin(nb, axis=0)
            idx = (np.arange(N) + np.array([-1, 0, 1])[arg]) % N
            G = P[idx]
        else:
            G = P[np.argmin(PF)][None, :]
        r1, r2 = rng.random((N, n)), rng.random((N, n))
        V = w * V + c1 * r1 * (P - X) + c2 * r2 * (G - X)
        V = np.clip(V, -vmax, vmax)
        X = X + V
        out = (X < problem.lo) | (X > problem.hi)
        X = problem.clip(X)
        V[out] *= -0.5   # частица «отскакивает» от границы
        for i in range(N):
            if t.exhausted:
                break
            F[i] = t(X[i])
            if F[i] < PF[i]:
                P[i], PF[i] = X[i], F[i]
        it += 1
        t.log(snapshot=X)
    return t.result("Рой частиц (PSO)", iterations=it)
