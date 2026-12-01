"""Метод разбиения по осям — DIRECT (DIviding RECTangles, Jones и др., 1993).

Многомерное обобщение идеи метода ломаных, которому не нужна константа Липшица.
Область нормируется в единичный гиперкуб и делится на гиперпрямоугольники, в центре
каждого вычислена f. На итерации выбираются «потенциально оптимальные»
прямоугольники j: существует K > 0, при котором

    f_j - K d_j <= f_i - K d_i  для всех i,        f_j - K d_j <= f_min - eps|f_min|,

где d_j — половина диагонали. Это точки нижней правой выпуклой оболочки на плоскости
(d, f): либо маленькие прямоугольники с низким f (локальный поиск), либо большие
(глобальный поиск) — то же, что выбор наинизшей вершины ломаной при всех L сразу.

Каждый выбранный прямоугольник делится на три части по длинным осям: сначала по той
оси, где пробные точки c ± d e_i дали меньшее значение (лучшие точки получают
большие прямоугольники).
"""
from __future__ import annotations

import numpy as np

from ..core import Problem, Result, Tracker


def _potentially_optimal(sizes, fvals, eps, fmin):
    """Индексы потенциально оптимальных прямоугольников."""
    keys = np.round(sizes, 12)
    uniq = np.unique(keys)
    # минимум f для каждого размера
    best_idx = []
    for u in uniq:
        ids = np.where(keys == u)[0]
        best_idx.append(ids[np.argmin(fvals[ids])])
    best_idx = np.array(best_idx)
    d = sizes[best_idx]
    fb = fvals[best_idx]
    chosen = []
    for j in range(len(best_idx)):
        lower = d < d[j]
        upper = d > d[j]
        k_low = np.max((fb[j] - fb[lower]) / (d[j] - d[lower])) if lower.any() else 0.0
        k_high = np.min((fb[upper] - fb[j]) / (d[upper] - d[j])) if upper.any() else np.inf
        if k_low > k_high + 1e-14 or k_high <= 0:
            continue
        if np.isfinite(k_high) and fb[j] - k_high * d[j] > fmin - eps * abs(fmin) + 1e-14:
            continue
        chosen.append(best_idx[j])
    return chosen


def direct(problem: Problem, max_evals: int = 3000, seed=None, eps: float = 1e-4,
           max_iter: int = 10_000) -> Result:
    t = Tracker(problem, max_evals)
    n = problem.dim
    lo, w = problem.lo, problem.width
    to_x = (lambda c: lo + c * w)

    centers = [np.full(n, 0.5)]
    levels = [np.zeros(n, dtype=int)]  # сторона по оси i равна 3^(-level_i)
    fvals = [t(to_x(centers[0]))]
    it = 0
    while t.left >= 2 and it < max_iter:  # делению нужно хотя бы 2 вычисления
        C = np.array(centers)
        Lv = np.array(levels)
        F = np.array(fvals)
        sizes = 0.5 * np.sqrt(np.sum((3.0 ** -Lv) ** 2, axis=1))
        po = _potentially_optimal(sizes, F, eps, float(F.min()))
        for j in po:
            if t.exhausted:
                break
            c = C[j]
            lev = levels[j].copy()
            kmin = lev.min()
            dims = np.where(lev == kmin)[0]
            delta = 3.0 ** -(kmin + 1)
            trial = []
            for i in dims:
                if t.left < 2:
                    break
                e = np.zeros(n)
                e[i] = delta
                cp, cm = c + e, c - e
                fp, fm = t(to_x(cp)), t(to_x(cm))
                trial.append((min(fp, fm), i, cp, fp, cm, fm))
            trial.sort(key=lambda r: r[0])
            for _, i, cp, fp, cm, fm in trial:
                lev[i] += 1
                for cc, ff in ((cp, fp), (cm, fm)):
                    centers.append(cc)
                    levels.append(lev.copy())
                    fvals.append(ff)
            levels[j] = lev
        it += 1
        t.log(snapshot=np.array([[*c, *(3.0 ** -l)] for c, l in zip(centers, levels)])
              if n == 2 and it % 2 == 0 else None)
    rects = np.array([[*c, *(3.0 ** -l)] for c, l in zip(centers, levels)])
    return t.result("Разбиение по осям (DIRECT)", rectangles=rects, n_rect=len(centers))
