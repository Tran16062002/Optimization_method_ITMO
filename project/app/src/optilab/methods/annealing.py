"""Имитация отжига (непрерывный вариант).

Из текущей точки x делается случайный шаг y = x + s * N(0, I) * ширина. Новая точка
принимается всегда, если она лучше, и с вероятностью exp(-(f(y) - f(x)) / T), если хуже.
  * T0 подбирается так, чтобы среднее пробное ухудшение принималось с вероятностью p0;
  * охлаждение геометрическое T_{k+1} = q * T_k, q рассчитан так, чтобы за бюджет
    температура упала до T0 * t_end_ratio;
  * на каждой температуре делается moves_per_t ходов; длина шага s подстраивается по
    доле принятых ходов (больше 50% — шаг растёт, меньше 20% — уменьшается).
"""
from __future__ import annotations

import numpy as np

from ..core import Problem, Result, Tracker, make_rng


def simulated_annealing(problem: Problem, max_evals: int = 3000, seed=None, x0=None,
                        p0: float = 0.8, t_end_ratio: float = 1e-4, step: float = 0.1,
                        moves_per_t: int | None = None) -> Result:
    rng = make_rng(seed)
    t = Tracker(problem, max_evals)
    n = problem.dim
    w = problem.width
    moves = moves_per_t or max(10, 10 * n)
    x = problem.clip(np.asarray(x0, float)) if x0 is not None else problem.random(rng)
    fx = t(x)
    # оценка начальной температуры по пробным ходам
    deltas = []
    for _ in range(min(20, max(2, t.left // 20))):
        y = problem.reflect(x + step * rng.normal(size=n) * w)
        fy = t(y)
        if fy > fx:
            deltas.append(fy - fx)
    T0 = (np.mean(deltas) / -np.log(p0)) if deltas else 1.0
    T = T0
    levels = max(1, t.left // moves)
    q = t_end_ratio ** (1.0 / levels)
    s = step
    temps, accept_rates = [], []
    while not t.exhausted:
        acc = 0
        for _ in range(moves):
            if t.exhausted:
                break
            y = problem.reflect(x + s * rng.normal(size=n) * w)
            fy = t(y)
            d = fy - fx
            if d <= 0 or rng.random() < np.exp(-d / max(T, 1e-300)):
                x, fx = y, fy
                acc += 1
        rate = acc / moves
        if rate > 0.5:
            s = min(s * 1.25, 0.5)
        elif rate < 0.2:
            s = max(s * 0.8, 1e-7)
        temps.append(T)
        accept_rates.append(rate)
        T *= q
        t.log(snapshot=x[None, :])
    return t.result("Имитация отжига", T0=T0, temperatures=temps, accept_rates=accept_rates)
