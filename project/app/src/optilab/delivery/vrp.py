"""Маршрутизация с ограничением грузоподъёмности (CVRP) для одного склада.

Решение кодируется перестановкой клиентов («гигантский маршрут»). Процедура split
разбивает её на рейсы оптимально — это задача о кратчайшем пути в ациклическом графе,
решаемая схемой Беллмана:

    V(0) = 0,
    V(k) = min_{i < k,  q_{p_{i+1}} + ... + q_{p_k} <= Q}  V(i) + c(рейс p_{i+1..k}),

где c(рейс) = F + c_km * (d(0, p_{i+1}) + sum d(p_t, p_{t+1}) + d(p_k, 0)), F — постоянные
затраты на рейс. Любое допустимое решение CVRP — разбиение некоторой перестановки,
поэтому оптимум по всем перестановкам с split — оптимум CVRP.
"""
from __future__ import annotations

import numpy as np

from ..methods.dp import route_length, split  # noqa: F401  (split — схема Беллмана, methods/dp.py)
from ..solver import PermutationTask, solve as solve_task


def make_cost(D, q, Q, c_km, F):
    return lambda perm: split(perm, D, q, Q, c_km, F)[0]


def solve(D, q, Q, c_km, F, method="sa", budget=6000, seed=0, **params):
    """Решить CVRP одного склада методом method через единый интерфейс solver.solve.
    Возвращает (Solution, рейсы, км)."""
    n = len(q)
    task = PermutationTask(cost=make_cost(D, q, Q, c_km, F), n=n, budget=budget,
                           eta=1.0 / (D + np.eye(n + 1) + 1e-9))
    sol = solve_task(method, task, seed=seed, **params)
    _, routes, km = split(sol.x, D, q, Q, c_km, F)
    return sol, routes, km


def recourse(routes, D, Qcap, samples, c_km, penalty=0.0):
    """Стоимость исправления плана при случайном спросе (стратегия «возврат на склад»):
    если машина не может забрать весь груз пункта, она едет на склад и возвращается,
    дополнительные км = 2 d(0, i), плюс штраф penalty за задержку остальных пунктов рейса. samples — матрица (S × n) реализаций спроса.
    Возвращает (средние доп. затраты, вероятность хотя бы одного возврата, доп. затраты
    в каждом сценарии)."""
    S = samples.shape[0]
    extra = np.zeros(S)
    fail_any = np.zeros(S, dtype=bool)
    for r in routes:
        load = np.zeros(S)
        cap = np.full(S, float(Qcap))
        for i in r:
            load = load + samples[:, i]
            over = load > cap + 1e-9
            if np.any(over):
                extra += over * (2 * D[0, i + 1] * c_km + penalty)
                fail_any |= over
                cap = np.where(over, cap + Qcap, cap)  # после возврата машина снова пустая
    return float(extra.mean()), float(fail_any.mean()), extra
