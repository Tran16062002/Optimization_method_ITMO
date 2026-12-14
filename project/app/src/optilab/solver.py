"""Единый интерфейс вызова методов оптимизации.

Модель задачи (optilab/delivery) не обращается к методам напрямую: она описывает
подзадачу объектом-задачей и вызывает

    sol = solve(method, task, seed=..., **params)

Тип задачи определяет, какие методы к ней применимы:

    ContinuousTask    непрерывная задача на прямоугольнике   de, pso, genetic, nelder_mead, ... (12 методов)
    LPTask            линейное программирование              simplex
    SeparableTask     min sum K_j D_j / Q_j + h Q_j / 2 при лимите   lagrange
    PermutationTask   задача на перестановках (CVRP)          sa, aco, ga, tabu, exact
    ScalarTask        функция одной переменной на отрезке      piyavsky, golden

Результат любого метода — Solution с одинаковыми полями: решение x, критерий f,
число итераций, число вычислений целевой функции, время, статус. Исходный результат
метода (с историей, таблицами и т. п.) доступен в поле raw.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .core import Problem
from .methods import METHODS, run
from .methods.lagrange_separable import eoq_cost, eoq_lagrange
from .methods.perm import PERM_METHODS, ant_colony_perm, exact_perm
from .methods.piyavsky import golden_section, piyavsky
from .methods.simplex import simplex


# ------------------------------------------------------------------ задачи


@dataclass
class ContinuousTask:
    problem: Problem
    budget: int = 3000


@dataclass
class LPTask:
    c: Any
    A: Any
    senses: list
    b: Any
    maximize: bool = False


@dataclass
class SeparableTask:
    D: Any
    K: Any
    h: float
    p: float
    B: float


@dataclass
class PermutationTask:
    cost: Callable
    n: int
    budget: int = 5000
    eta: Any = None          # эвристика 1/d для муравьиного алгоритма


@dataclass
class ScalarTask:
    f: Callable
    a: float
    b: float
    eps: float = 0.01
    maximize: bool = False


@dataclass
class Solution:
    method: str
    name: str
    x: Any
    f: float
    iterations: int
    evaluations: int
    time: float
    status: str = "ok"
    history: list = field(default_factory=list)          # лучшее f по ходу расчёта
    history_evals: list = field(default_factory=list)    # число вычислений к этому моменту
    raw: Any = None


# ------------------------------------------------------------------ адаптеры


def _continuous(method, task, seed, **params):
    r = run(method, task.problem, max_evals=task.budget, seed=seed, **params)
    return Solution(method, METHODS[method]["name"], r.x, r.f, r.nit, r.nfev, r.time, "ok",
                    list(r.history_f), list(r.history_nfev), r)


def _simplex(method, task, seed, **params):
    t0 = time.perf_counter()
    r = simplex(task.c, task.A, task.senses, task.b, maximize=task.maximize, **params)
    return Solution(method, "Двухфазный симплекс-метод", r.x, r.f if r.f is not None else np.nan, r.iterations,
                    r.iterations, time.perf_counter() - t0, r.status, raw=r)


def _lagrange(method, task, seed, **params):
    t0 = time.perf_counter()
    r = eoq_lagrange(task.D, task.K, task.h, task.p, task.B, **params)
    f = eoq_cost(r["Q"], task.D, task.K, task.h)
    return Solution(method, "Метод множителей Лагранжа", r["Q"], f, len(r["steps"]), len(r["steps"]) + 1,
                    time.perf_counter() - t0, "ok", raw=r)


def _perm(method, task, seed, **params):
    if method == "exact":
        r = exact_perm(task.cost, task.n, **params)
    elif method == "aco":
        if task.eta is None:
            raise ValueError("Муравьиному алгоритму нужна эвристика task.eta")
        r = ant_colony_perm(task.cost, task.n, task.eta, max_evals=task.budget, seed=seed, **params)
    else:
        r = PERM_METHODS[method][1](task.cost, task.n, max_evals=task.budget, seed=seed, **params)
    return Solution(method, r.method, r.perm, r.cost, r.nit, r.nfev, r.time, "ok",
                    list(r.history), list(r.history_nfev), r)


def _piyavsky(method, task, seed, **params):
    r = piyavsky(task.f, task.a, task.b, eps=task.eps, maximize=task.maximize, **params)
    return Solution(method, "Метод ломаных", r.x, r.f, r.nit, r.nfev, r.time, "ok", raw=r)


def _golden(method, task, seed, **params):
    t0 = time.perf_counter()
    g = (lambda x: -task.f(x)) if task.maximize else task.f
    x, fx, it, hist = golden_section(g, task.a, task.b, **params)
    return Solution(method, "Золотое сечение", x, -fx if task.maximize else fx, it, it + 2,
                    time.perf_counter() - t0, "ok", raw=hist)


REGISTRY: dict[type, dict[str, Callable]] = {
    ContinuousTask: {k: _continuous for k in METHODS},
    LPTask: {"simplex": _simplex},
    SeparableTask: {"lagrange": _lagrange},
    PermutationTask: {**{k: _perm for k in PERM_METHODS}, "exact": _perm},
    ScalarTask: {"piyavsky": _piyavsky, "golden": _golden},
}


def methods_for(task_type: type) -> list[str]:
    return list(REGISTRY[task_type])


def solve(method: str, task, seed: int | None = None, **params) -> Solution:
    """Решить задачу task методом method. Метод должен подходить к типу задачи."""
    table = REGISTRY.get(type(task))
    if table is None:
        raise TypeError(f"Неизвестный тип задачи: {type(task).__name__}")
    if method not in table:
        raise ValueError(f"Метод {method!r} не применим к задаче {type(task).__name__}; "
                         f"допустимые: {', '.join(table)}")
    return table[method](method, task, seed, **params)
