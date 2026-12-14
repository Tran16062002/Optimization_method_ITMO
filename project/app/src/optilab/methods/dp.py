"""Динамическое программирование: распределение ресурса между проектами
(пример из методички) и общий вариант с произвольным шагом сетки.

Функция Беллмана  V_k(s) — наибольший доход проектов k..n при остатке ресурса s:

    V_{n+1}(0) = 0,  V_{n+1}(s > 0) = -inf   (весь ресурс должен быть распределён)
    V_k(s) = max_{0 <= u <= s} [ r_k(u) + V_{k+1}(s - u) ].

Если остаток разрешено не использовать (full=False), V_{n+1}(s) = 0 для всех s.
"""
from __future__ import annotations

from itertools import product
from math import inf

import numpy as np


def allocate_resource(income, resource: int, full: bool = True):
    """income[k][u] — доход проекта k при выделении u единиц (u = 0..resource).
    Возвращает (оптимум, один оптимальный план, таблица V, таблица всех оптимальных u)."""
    if not isinstance(resource, int) or resource < 0:
        raise ValueError("Объём ресурса должен быть неотрицательным целым числом.")
    if not income:
        raise ValueError("Необходимо задать хотя бы один проект.")
    if any(len(row) != resource + 1 for row in income):
        raise ValueError("Для каждого проекта задайте доходы для всех объёмов от 0 до resource.")
    n = len(income)
    value = [[-inf] * (resource + 1) for _ in range(n + 1)]
    actions = [[[] for _ in range(resource + 1)] for _ in range(n)]
    if full:
        value[n][0] = 0
    else:
        value[n] = [0] * (resource + 1)
    for k in range(n - 1, -1, -1):          # обратный проход
        for s in range(resource + 1):
            for u in range(s + 1):
                fut = value[k + 1][s - u]
                if fut == -inf:
                    continue
                cand = income[k][u] + fut
                if cand > value[k][s] + 1e-12:
                    value[k][s] = cand
                    actions[k][s] = [u]
                elif abs(cand - value[k][s]) <= 1e-12:
                    actions[k][s].append(u)
    if value[0][resource] == -inf:
        raise ValueError("Допустимого распределения нет")
    plan, s = [], resource                 # прямой проход
    for k in range(n):
        u = actions[k][s][0]
        plan.append(u)
        s -= u
    return value[0][resource], plan, value, actions


def all_optimal_plans(actions, resource):
    """Все оптимальные планы по таблице оптимальных управлений."""
    n = len(actions)
    out = []

    def rec(k, s, acc):
        if k == n:
            out.append(tuple(acc))
            return
        for u in actions[k][s]:
            rec(k + 1, s - u, acc + [u])

    rec(0, resource, [])
    return out


def brute_force(income, resource, full=True):
    n = len(income)
    best, plans = -inf, []
    for plan in product(range(resource + 1), repeat=n):
        if (sum(plan) != resource) if full else (sum(plan) > resource):
            continue
        v = sum(income[k][plan[k]] for k in range(n))
        if v > best + 1e-12:
            best, plans = v, [plan]
        elif abs(v - best) <= 1e-12:
            plans.append(plan)
    return best, plans


# ------------------------------------------------------------------ split (CVRP)
# Разбиение перестановки клиентов на рейсы с ограничением вместимости — задача о
# кратчайшем пути в ациклическом графе, схема Беллмана:
#   V(0) = 0,
#   V(k) = min_{i < k, q_{p_{i+1}} + ... + q_{p_k} <= Q}  V(i) + F + c_km * длина(p_{i+1..k}).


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
