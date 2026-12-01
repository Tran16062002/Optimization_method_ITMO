"""Поиск кукушки (Cuckoo Search, Ян и Деб, 2009) с полётами Леви.

  1) Каждое гнездо x_i порождает кукушку x_i + alpha * L(beta) * (x_i - x_best) * N(0, 1),
     где шаг L(beta) с тяжёлым хвостом генерируется алгоритмом Мантеньи (beta = 1.5).
     Кукушка подкладывает яйцо в случайное гнездо j; если оно лучше — замена.
  2) Доля pa худших гнёзд «обнаруживается хозяином» и строится заново смещением
     x_i + r (x_a - x_b) (случайное блуждание).
Длинные редкие прыжки Леви дают глобальный поиск, короткие частые — локальный.
"""
from __future__ import annotations

from math import gamma, pi, sin

import numpy as np

from ..core import Problem, Result, Tracker, make_rng


def levy_step(rng, size, beta=1.5):
    sigma_u = (gamma(1 + beta) * sin(pi * beta / 2)
               / (gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = rng.normal(0, sigma_u, size)
    v = rng.normal(0, 1, size)
    return u / np.abs(v) ** (1 / beta)


def cuckoo_search(problem: Problem, max_evals: int = 3000, seed=None, n_nests: int = 25,
                  pa: float = 0.25, alpha: float = 0.01, beta: float = 1.5) -> Result:
    rng = make_rng(seed)
    t = Tracker(problem, max_evals)
    N, n = n_nests, problem.dim
    X = problem.random(rng, N)
    F = t.many(X)
    t.log(snapshot=X)
    gen = 0
    while not t.exhausted:
        best = X[np.argmin(F)]
        # 1) полёты Леви
        steps = levy_step(rng, (N, n), beta)
        is_best = np.all(X == best, axis=1, keepdims=True)  # у лучшего гнезда (x - best) = 0
        Y = (X + alpha * steps * (X - best) * rng.normal(size=(N, n))
             + alpha * steps * problem.width * is_best)
        Y = problem.reflect(Y)
        for i in range(N):
            if t.exhausted:
                break
            fy = t(Y[i])
            j = rng.integers(N)
            if fy < F[j]:
                X[j], F[j] = Y[i], fy
        # 2) обнаружение и перестройка доли pa гнёзд
        if not t.exhausted:
            found = rng.random((N, n)) < pa
            p1, p2 = rng.permutation(N), rng.permutation(N)
            Z = problem.reflect(X + rng.random((N, 1)) * (X[p1] - X[p2]) * found)
            for i in range(N):
                if t.exhausted:
                    break
                if not found[i].any():
                    continue
                fz = t(Z[i])
                if fz < F[i]:
                    X[i], F[i] = Z[i], fz
        gen += 1
        t.log(snapshot=X)
    return t.result("Поиск кукушки", generations=gen)
