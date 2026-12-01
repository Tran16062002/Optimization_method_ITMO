"""Поиск с запретами (Tabu Search) для непрерывных функций
(упрощённая схема по Шелуа и Сиарри, 2000).

  * Окрестность текущей точки — n_neighbors случайных точек в шаре радиуса h
    (по одной на каждую «кольцевую» зону, чтобы были и близкие, и дальние шаги).
  * Список запретов хранит последние tenure посещённых точек; кандидат запрещён,
    если он ближе r_tabu к любой из них (не возвращаемся туда, где уже были).
  * Критерий стремления (aspiration): запрещённый кандидат разрешается, если он лучше
    рекорда.
  * Переход выполняется к лучшему разрешённому соседу, даже если он хуже текущей
    точки — так метод выходит из локальных минимумов.
  * Интенсификация: если рекорд не улучшается stall итераций, радиус h уменьшается
    вдвое и поиск продолжается из рекорда; при очень малом h — диверсификация
    (перезапуск из случайной точки с исходным радиусом).
"""
from __future__ import annotations

import numpy as np

from ..core import Problem, Result, Tracker, make_rng


def tabu_search(problem: Problem, max_evals: int = 3000, seed=None, n_neighbors: int = 12,
                tenure: int = 10, radius: float = 0.1, tabu_radius: float = 0.3,
                stall: int = 8) -> Result:
    rng = make_rng(seed)
    t = Tracker(problem, max_evals)
    n = problem.dim
    W = problem.width
    h0 = radius
    h = h0
    x = problem.random(rng)
    fx = t(x)
    best_x, best_f = x.copy(), fx
    tabu: list[np.ndarray] = [x.copy()]
    since = 0
    restarts = shrinks = 0
    while not t.exhausted:
        # кандидаты: направления равномерно на сфере, длина — в своей зоне радиуса
        D = rng.normal(size=(n_neighbors, n))
        D /= np.linalg.norm(D, axis=1, keepdims=True)
        rings = (np.arange(n_neighbors) + rng.random(n_neighbors)) / n_neighbors
        C = problem.clip(x + D * (rings * h)[:, None] * W)
        best_c, best_cf = None, np.inf
        T = np.array(tabu)
        for c in C:
            if t.exhausted:
                break
            fc = t(c)
            dist = np.min(np.linalg.norm((T - c) / W, axis=1))
            is_tabu = dist < tabu_radius * h
            if is_tabu and fc >= best_f:   # запрет, если не сработал критерий стремления
                continue
            if fc < best_cf:
                best_c, best_cf = c, fc
        if best_c is not None:
            x, fx = best_c, best_cf
            tabu.append(x.copy())
            if len(tabu) > tenure:
                tabu.pop(0)
        if fx < best_f - 1e-15:
            best_x, best_f = x.copy(), fx
            since = 0
        else:
            since += 1
        if since >= stall:
            since = 0
            h *= 0.5
            shrinks += 1
            x, fx = best_x.copy(), best_f
            if h < 1e-6:
                h = h0
                x = problem.random(rng)
                fx = t(x) if not t.exhausted else fx
                tabu = [x.copy()]
                restarts += 1
        t.log(snapshot=np.vstack([x[None, :], np.array(tabu)]))
    return t.result("Поиск с запретами", shrinks=shrinks, restarts=restarts)
