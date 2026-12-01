"""Алгоритм пчелиной колонии (ABC, Карабога, 2005).

SN источников нектара — кандидаты решения. Цикл:
  1) рабочие пчёлы: у каждого источника x_i меняется одна случайная координата
     v_ij = x_ij + phi (x_ij - x_kj), phi ~ U(-1, 1), k != i; жадный выбор;
  2) пчёлы-наблюдатели выбирают источники с вероятностью, пропорциональной
     приспособленности fit = 1/(1+f) (f >= 0) или 1+|f| (f < 0), и делают тот же шаг;
  3) разведчики: источник, который не улучшался `limit` раз, заменяется случайным.
"""
from __future__ import annotations

import numpy as np

from ..core import Problem, Result, Tracker, make_rng


def _fitness(F):
    return np.where(F >= 0, 1.0 / (1.0 + F), 1.0 + np.abs(F))


def bee_colony(problem: Problem, max_evals: int = 3000, seed=None, n_sources: int = 20,
               limit: int | None = None) -> Result:
    rng = make_rng(seed)
    t = Tracker(problem, max_evals)
    SN, n = n_sources, problem.dim
    limit = limit or SN * n
    X = problem.random(rng, SN)
    F = t.many(X)
    trials = np.zeros(SN, dtype=int)
    scouts = 0

    def try_move(i):
        k = rng.integers(SN - 1)
        k += k >= i
        j = rng.integers(n)
        v = X[i].copy()
        v[j] += rng.uniform(-1, 1) * (X[i, j] - X[k, j])
        v = problem.clip(v)
        fv = t(v)
        if fv < F[i]:
            X[i], F[i] = v, fv
            trials[i] = 0
        else:
            trials[i] += 1

    t.log(snapshot=X)
    while not t.exhausted:
        for i in range(SN):            # рабочие пчёлы
            if t.exhausted:
                break
            try_move(i)
        fit = _fitness(F)
        p = fit / fit.sum()
        for _ in range(SN):            # наблюдатели
            if t.exhausted:
                break
            try_move(int(rng.choice(SN, p=p)))
        worst = int(np.argmax(trials))  # разведчик
        if trials[worst] > limit and not t.exhausted:
            X[worst] = problem.random(rng)
            F[worst] = t(X[worst])
            trials[worst] = 0
            scouts += 1
        t.log(snapshot=X)
    return t.result("Пчелиная колония (ABC)", scouts=scouts)
