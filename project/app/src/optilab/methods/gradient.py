"""Градиентный спуск с выбором шага по правилу Армихо (дробление шага).

    x_{k+1} = P(x_k - a_k * grad f(x_k) / |grad f(x_k)|),

где P — проекция на допустимый прямоугольник, а длина шага a_k уменьшается вдвое,
пока не выполнено условие достаточного убывания

    f(x_{k+1}) <= f(x_k) - c * a_k * |grad f(x_k)|.

После успешного шага пробная длина удваивается (шаг может расти).
Если градиент не задан аналитически, он вычисляется центральными разностями
(2n вычислений f). Метод локальный: после остановки (|grad| < tol или шаг стал
слишком мал) он перезапускается из случайной точки, пока не исчерпан бюджет
(мультистарт).
"""
from __future__ import annotations

import numpy as np

from ..core import Problem, Result, Tracker, make_rng


def numeric_grad(f, x, h):
    g = np.empty_like(x)
    for i in range(x.size):
        e = np.zeros_like(x)
        e[i] = h[i]
        g[i] = (f(x + e) - f(x - e)) / (2 * h[i])
    return g


def gradient_descent(problem: Problem, max_evals: int = 3000, seed=None, x0=None,
                     step0: float = 0.1, c: float = 1e-4, tol: float = 1e-8,
                     multistart: bool = True, use_analytic: bool = True) -> Result:
    rng = make_rng(seed)
    t = Tracker(problem, max_evals)
    W = float(np.max(problem.width))
    h = 1e-6 * np.maximum(problem.width, 1.0)
    use_grad = problem.grad if (use_analytic and problem.grad is not None) else None
    starts = 0
    while not t.exhausted:
        if x0 is not None and starts == 0:
            x = problem.clip(np.asarray(x0, float))
        else:
            x = problem.random(rng)
        starts += 1
        fx = t(x)
        a = step0 * W
        while not t.exhausted:
            g = use_grad(x) if use_grad else numeric_grad(t, x, h)
            gn = float(np.linalg.norm(g))
            if not np.isfinite(gn) or gn < tol:
                break
            u = g / gn
            a = min(2.0 * a, W)
            accepted = False
            while not t.exhausted and a > 1e-12 * W:
                x_new = problem.clip(x - a * u)
                f_new = t(x_new)
                if f_new <= fx - c * a * gn:
                    accepted = True
                    break
                a *= 0.5
            t.log(snapshot=x[None, :])
            if not accepted:
                break
            x, fx = x_new, f_new
        if not multistart:
            break
    return t.result("Градиентный спуск", starts=starts)
