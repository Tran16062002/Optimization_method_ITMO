"""Сравнение методов на тестовых функциях при одинаковом бюджете вычислений f."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .functions import get_problem
from .methods import METHODS, run

SUCCESS_TOL = 1e-4


def convergence_curve(res, f_opt, grid):
    """Ошибка лучшего найденного значения f_best - f* в точках сетки по nfev."""
    if not res.history_nfev:
        return np.full(len(grid), res.f - f_opt)
    n = np.asarray(res.history_nfev)
    fb = np.asarray(res.history_f)
    idx = np.searchsorted(n, grid, side="right") - 1
    out = np.where(idx >= 0, fb[np.clip(idx, 0, len(fb) - 1)], np.nan) - f_opt
    return np.maximum(out, 0.0)


def benchmark(functions=("sphere", "rosenbrock", "rastrigin", "ackley", "griewank", "levy",
                         "schwefel", "himmelblau"),
              methods=None, dim=2, budget=3000, seeds=range(10), shift=True, progress=None):
    methods = list(methods or METHODS)
    grid = np.unique(np.geomspace(10, budget, 40).astype(int))
    rows, curves = [], {}
    total = len(functions) * len(methods)
    done = 0
    for fn in functions:
        prob = get_problem(fn, dim, shift=shift)
        f_opt = prob.f_opt if prob.f_opt is not None else 0.0
        for key in methods:
            errs = []
            for s in seeds:
                r = run(key, prob, max_evals=budget, seed=s)
                err = max(0.0, r.f - f_opt)
                errs.append(convergence_curve(r, f_opt, grid))
                rows.append({"function": prob.name, "fkey": fn, "method": METHODS[key]["name"],
                             "mkey": key, "seed": s, "f": r.f, "error": err, "nfev": r.nfev,
                             "time_ms": 1000 * r.time, "success": err <= SUCCESS_TOL})
            with warnings.catch_warnings():  # до первой итерации значений ещё нет (NaN)
                warnings.simplefilter("ignore", RuntimeWarning)
                curves[(fn, key)] = np.nanmedian(np.array(errs), axis=0)
            done += 1
            if progress:
                progress(done / total, f"{prob.name}: {METHODS[key]['name']}")
    df = pd.DataFrame(rows)
    return df, curves, grid


def summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["function", "method"], sort=False)
    out = g.agg(median_error=("error", "median"), best_error=("error", "min"),
                worst_error=("error", "max"), success=("success", "mean"),
                time_ms=("time_ms", "mean")).reset_index()
    out["success"] = (100 * out["success"]).round(0)
    return out


def ranking(df: pd.DataFrame) -> pd.DataFrame:
    """Средний ранг метода по медианной ошибке (1 — лучший) и общая доля успехов."""
    s = summary(df)
    s["rank"] = s.groupby("function")["median_error"].rank(method="average")
    r = s.groupby("method").agg(avg_rank=("rank", "mean"), success=("success", "mean"),
                                time_ms=("time_ms", "mean")).reset_index()
    return r.sort_values("avg_rank").reset_index(drop=True)
