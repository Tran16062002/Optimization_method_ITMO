"""Генетический алгоритм с вещественным кодированием.

Поколение: отбор родителей -> кроссовер с вероятностью pc -> мутация с вероятностью
pm на координату -> элитизм (лучшие `elite` особей переходят без изменений).
Операторы выбираются по имени из operators.py, поэтому можно сравнивать, например,
BLX-α и SBX или гауссову и полиномиальную мутацию.
Гауссова мутация затухает: sigma_k = sigma0 * (1 - доля потраченного бюджета) + 0.01*sigma0.
"""
from __future__ import annotations

import numpy as np

from ..core import Problem, Result, Tracker, make_rng
from .operators import CROSSOVER, MUTATION, SELECTION


def genetic(problem: Problem, max_evals: int = 3000, seed=None, pop_size: int = 50,
            selection: str = "tournament", crossover: str = "blx", mutation: str = "gauss",
            pc: float = 0.9, pm: float | None = None, sigma: float = 0.1,
            elite: int = 2, alpha: float = 0.5, eta: float = 15.0) -> Result:
    rng = make_rng(seed)
    t = Tracker(problem, max_evals)
    n = problem.dim
    pm = 1.0 / n if pm is None else pm
    lo, hi = problem.lo, problem.hi
    sel, cx, mut = SELECTION[selection], CROSSOVER[crossover], MUTATION[mutation]
    P = problem.random(rng, pop_size)
    F = t.many(P)
    t.log(snapshot=P)
    gen = 0
    while not t.exhausted:
        frac = t.nfev / t.max_evals
        sig = sigma * (1 - frac) + 0.01 * sigma
        order = np.argsort(F)
        P, F = P[order], F[order]
        children = [P[i].copy() for i in range(min(elite, pop_size))]
        child_f = list(F[:len(children)])
        parents = sel(F, pop_size, rng)
        k = 0
        while len(children) < pop_size:
            a, b = P[parents[k % pop_size]], P[parents[(k + 1) % pop_size]]
            k += 2
            c1, c2 = cx(a, b, rng, alpha=alpha, eta=eta) if rng.random() < pc else (a.copy(), b.copy())
            for c in (c1, c2):
                if len(children) >= pop_size:
                    break
                c = mut(c, rng, lo, hi, pm, sigma=sig)
                children.append(problem.reflect(c))
                child_f.append(None)
        P = np.array(children)
        new = [i for i, v in enumerate(child_f) if v is None]
        F = np.array([v if v is not None else np.inf for v in child_f], dtype=float)
        for i in new:
            if t.exhausted:
                break
            F[i] = t(P[i])
        gen += 1
        t.log(snapshot=P)
    return t.result("Генетический алгоритм", generations=gen)
