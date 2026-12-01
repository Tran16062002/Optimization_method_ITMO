"""Эволюционные методы: эволюционная стратегия (mu, lambda)-ES и дифференциальная
эволюция DE/rand/1/bin.

Эволюционная стратегия с самоадаптацией шагов (Швефель, Рехенберг):
  каждая особь — пара (x, sigma); у потомка
      sigma' = sigma * exp(tau0 N(0,1) + tau N_i(0,1)),   x' = x + sigma' * N(0, I),
  где родители выбраны случайно, а x и sigma — промежуточная рекомбинация двух
  родителей. Отбор: mu лучших из lambda потомков (запятая) или из mu + lambda (плюс).

Дифференциальная эволюция (Сторн и Прайс):
  мутант v = x_r1 + F (x_r2 - x_r3), биномиальный кроссовер с вероятностью CR,
  жадная замена x_i, если потомок не хуже.
"""
from __future__ import annotations

import numpy as np

from ..core import Problem, Result, Tracker, make_rng


def evolution_strategy(problem: Problem, max_evals: int = 3000, seed=None, mu: int = 10,
                       lam: int = 70, plus: bool = False, sigma0: float = 0.2) -> Result:
    rng = make_rng(seed)
    t = Tracker(problem, max_evals)
    n = problem.dim
    tau0, tau = 1 / np.sqrt(2 * n), 1 / np.sqrt(2 * np.sqrt(n))
    X = problem.random(rng, mu)
    S = np.full((mu, n), sigma0) * problem.width
    F = t.many(X)
    t.log(snapshot=X)
    gen = 0
    while not t.exhausted:
        a, b = rng.integers(mu, size=lam), rng.integers(mu, size=lam)
        Xc = 0.5 * (X[a] + X[b])
        Sc = 0.5 * (S[a] + S[b])
        Sc = Sc * np.exp(tau0 * rng.normal(size=(lam, 1)) + tau * rng.normal(size=(lam, n)))
        Sc = np.clip(Sc, 1e-12 * problem.width, 0.5 * problem.width)
        Xc = problem.reflect(Xc + Sc * rng.normal(size=(lam, n)))
        Fc = np.full(lam, np.inf)
        for i in range(lam):
            if t.exhausted:
                break
            Fc[i] = t(Xc[i])
        if plus:
            Xc, Sc, Fc = np.r_[X, Xc], np.r_[S, Sc], np.r_[F, Fc]
        idx = np.argsort(Fc)[:mu]
        X, S, F = Xc[idx], Sc[idx], Fc[idx]
        gen += 1
        t.log(snapshot=X)
    name = f"Эволюционная стратегия ({mu}{'+' if plus else ','}{lam})"
    return t.result(name, generations=gen, mean_sigma=float(np.mean(S / problem.width)))


def differential_evolution(problem: Problem, max_evals: int = 3000, seed=None,
                           pop_size: int = 20, F: float = 0.7,
                           CR: float = 0.9) -> Result:
    rng = make_rng(seed)
    t = Tracker(problem, max_evals)
    n = problem.dim
    NP = max(4, pop_size)
    X = problem.random(rng, NP)
    FX = t.many(X)
    t.log(snapshot=X)
    gen = 0
    while not t.exhausted:
        for i in range(NP):
            if t.exhausted:
                break
            r = rng.choice(np.delete(np.arange(NP), i), 3, replace=False)
            v = X[r[0]] + F * (X[r[1]] - X[r[2]])
            mask = rng.random(n) < CR
            mask[rng.integers(n)] = True
            u = problem.reflect(np.where(mask, v, X[i]))
            fu = t(u)
            if fu <= FX[i]:
                X[i], FX[i] = u, fu
        gen += 1
        t.log(snapshot=X)
    return t.result("Дифференциальная эволюция", generations=gen)
