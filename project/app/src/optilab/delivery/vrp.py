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

from ..methods.perm import PERM_METHODS, ant_colony_perm, exact_perm


def split(perm, D, q, Q, c_km, F):
    """Оптимальное разбиение перестановки на рейсы. D — матрица расстояний с депо в 0,
    клиенты 1..n; perm — номера клиентов 0..n-1. Возвращает (стоимость, рейсы, длина км)."""
    p = np.asarray(perm) + 1
    n = len(p)
    V = np.full(n + 1, np.inf)
    V[0] = 0.0
    prev = np.zeros(n + 1, dtype=int)
    for i in range(n):
        if not np.isfinite(V[i]):
            continue
        load, inner = 0.0, 0.0
        for k in range(i, n):
            load += q[p[k] - 1]
            if load > Q + 1e-9:
                break
            if k > i:
                inner += D[p[k - 1], p[k]]
            closed = D[0, p[i]] + inner + D[p[k], 0]       # длина рейса p_{i+1..k}
            cost = V[i] + F + c_km * closed
            if cost < V[k + 1] - 1e-12:
                V[k + 1] = cost
                prev[k + 1] = i
    if not np.isfinite(V[n]):
        return np.inf, [], np.inf
    routes, k = [], n
    while k > 0:
        i = prev[k]
        routes.append(list(p[i:k] - 1))
        k = i
    routes = routes[::-1]
    km = sum(route_length(r, D) for r in routes)
    return float(V[n]), routes, float(km)


def route_length(route, D):
    path = np.r_[0, np.asarray(route) + 1, 0]
    return float(D[path[:-1], path[1:]].sum())


def make_cost(D, q, Q, c_km, F):
    return lambda perm: split(perm, D, q, Q, c_km, F)[0]


def solve(D, q, Q, c_km, F, method="sa", budget=6000, seed=0, **params):
    """Решить CVRP выбранной метаэвристикой. Возвращает (PermResult, рейсы, км)."""
    n = len(q)
    cost = make_cost(D, q, Q, c_km, F)
    if method == "exact":
        res = exact_perm(cost, n)
    elif method == "aco":
        eta = 1.0 / (D + np.eye(n + 1) + 1e-9)
        res = ant_colony_perm(cost, n, eta, max_evals=budget, seed=seed, **params)
    else:
        res = PERM_METHODS[method][1](cost, n, max_evals=budget, seed=seed, **params)
    _, routes, km = split(res.perm, D, q, Q, c_km, F)
    return res, routes, km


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
