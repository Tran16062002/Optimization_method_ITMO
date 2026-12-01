"""Метод Нелдера–Мида (деформируемого многогранника).

Симплекс из n+1 вершин на каждой итерации:
  1) упорядочивается: f(x_1) <= ... <= f(x_{n+1});
  2) отражение худшей вершины через центр тяжести остальных: x_r = c + a(c - x_{n+1});
  3) растяжение x_e = c + g(x_r - c), если отражение дало новый рекорд;
  4) сжатие (внешнее или внутреннее) x_c = c + r(x_r - c) / c - r(c - x_{n+1}),
     если отражённая точка не лучше второй с конца;
  5) редукция (сжатие всего симплекса к лучшей вершине с коэффициентом s).
Коэффициенты по умолчанию: a = 1, g = 2, r = 0.5, s = 0.5.
Когда симплекс выродился (размер < tol), метод перезапускается с новым симплексом
из случайной точки (рестарт), пока не исчерпан бюджет.
"""
from __future__ import annotations

import numpy as np

from ..core import Problem, Result, Tracker, make_rng


def nelder_mead(problem: Problem, max_evals: int = 3000, seed=None, x0=None,
                alpha: float = 1.0, gamma: float = 2.0, rho: float = 0.5, sigma: float = 0.5,
                init_step: float = 0.1, tol: float = 1e-10, restarts: bool = True) -> Result:
    rng = make_rng(seed)
    t = Tracker(problem, max_evals)
    n = problem.dim
    counts = {"отражение": 0, "растяжение": 0, "сжатие": 0, "редукция": 0}
    n_restarts = 0
    first = True
    while not t.exhausted:
        start = problem.clip(np.asarray(x0, float)) if (x0 is not None and first) \
            else problem.random(rng)
        first = False
        S = np.tile(start, (n + 1, 1))
        for i in range(n):
            step = init_step * problem.width[i]
            S[i + 1, i] += step if start[i] + step <= problem.hi[i] else -step
        F = np.array([t(x) for x in S])
        while not t.exhausted:
            idx = np.argsort(F)
            S, F = S[idx], F[idx]
            t.log(snapshot=S)
            size = np.max(np.abs(S[1:] - S[0]) / problem.width)
            if size < tol or (F[-1] - F[0]) < tol * (abs(F[0]) + tol):
                break
            c = S[:-1].mean(axis=0)
            xr = problem.reflect(c + alpha * (c - S[-1]))
            fr = t(xr)
            if F[0] <= fr < F[-2]:
                S[-1], F[-1] = xr, fr
                counts["отражение"] += 1
                continue
            if fr < F[0]:
                xe = problem.reflect(c + gamma * (xr - c))
                fe = t(xe)
                if fe < fr:
                    S[-1], F[-1] = xe, fe
                    counts["растяжение"] += 1
                else:
                    S[-1], F[-1] = xr, fr
                    counts["отражение"] += 1
                continue
            if fr < F[-1]:   # внешнее сжатие
                xc = c + rho * (xr - c)
                fc = t(xc)
                ok = fc <= fr
            else:            # внутреннее сжатие
                xc = c + rho * (S[-1] - c)
                fc = t(xc)
                ok = fc < F[-1]
            if ok:
                S[-1], F[-1] = xc, fc
                counts["сжатие"] += 1
                continue
            counts["редукция"] += 1
            for i in range(1, n + 1):
                if t.exhausted:
                    break
                S[i] = S[0] + sigma * (S[i] - S[0])
                F[i] = t(S[i])
        if not restarts:
            break
        n_restarts += 1
    return t.result("Нелдер–Мид", operations=counts, restarts=n_restarts)
