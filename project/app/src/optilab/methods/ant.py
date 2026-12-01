"""Муравьиный алгоритм для непрерывных функций ACO_R (Соча и Дориго, 2008).

Вместо матрицы феромона на рёбрах хранится архив k лучших решений. Решение с рангом l
получает вес w_l ~ exp(-(l-1)^2 / (2 q^2 k^2)) — это «количество феромона».
Новый муравей выбирает решение архива с вероятностью ~ w_l и сэмплирует каждую
координату из нормального распределения с центром в нём и с разбросом

    sigma_i = xi * sum_e |x_e,i - x_l,i| / (k - 1),

т.е. средним расстоянием до остальных решений архива (xi — скорость испарения:
чем меньше, тем быстрее сходимость). После итерации архив пополняется муравьями и
обрезается до k лучших (испарение плохих решений).

Классический муравьиный алгоритм для задачи коммивояжёра — в tsp.py.
"""
from __future__ import annotations

import numpy as np

from ..core import Problem, Result, Tracker, make_rng


def ant_colony_continuous(problem: Problem, max_evals: int = 3000, seed=None,
                          archive: int = 30, ants: int = 10, q: float = 0.2,
                          xi: float = 0.85) -> Result:
    rng = make_rng(seed)
    t = Tracker(problem, max_evals)
    k, n = archive, problem.dim
    A = problem.random(rng, k)
    FA = t.many(A)
    order = np.argsort(FA)
    A, FA = A[order], FA[order]
    ranks = np.arange(1, k + 1)
    w = np.exp(-(ranks - 1) ** 2 / (2 * (q * k) ** 2)) / (q * k * np.sqrt(2 * np.pi))
    p = w / w.sum()
    t.log(snapshot=A)
    it = 0
    while not t.exhausted:
        new = []
        for _ in range(ants):
            if t.exhausted:
                break
            l = rng.choice(k, p=p)
            sigma = xi * np.sum(np.abs(A - A[l]), axis=0) / (k - 1)
            x = problem.reflect(A[l] + sigma * rng.normal(size=n))
            new.append((x, t(x)))
        if new:
            X = np.array([a for a, _ in new])
            FX = np.array([b for _, b in new])
            A, FA = np.r_[A, X], np.r_[FA, FX]
            order = np.argsort(FA)[:k]
            A, FA = A[order], FA[order]
        it += 1
        t.log(snapshot=A)
    return t.result("Муравьиный алгоритм (ACO_R)", iterations=it)
