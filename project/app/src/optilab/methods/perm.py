"""Метаэвристики на перестановках с произвольной функцией стоимости cost(perm).

Используются для задачи маршрутизации с ограничением грузоподъёмности (CVRP):
перестановка — «гигантский маршрут» по всем клиентам, а cost() разбивает его на
рейсы оптимально (процедура split, схема Беллмана) — см. delivery/vrp.py.

Бюджет max_evals — число вычислений cost(). Все методы детерминированы при
фиксированном seed.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from itertools import permutations

import numpy as np

from ..core import make_rng
from .operators import PERM_CROSSOVER, PERM_MUTATION, tournament


@dataclass
class PermResult:
    method: str
    perm: np.ndarray
    cost: float
    nfev: int
    nit: int
    time: float
    history: list[float] = field(default_factory=list)
    history_nfev: list[int] = field(default_factory=list)
    extra: dict = field(default_factory=dict)


class _Counter:
    def __init__(self, cost, max_evals, name):
        self.cost, self.max_evals, self.name = cost, int(max_evals), name
        self.nfev, self.best, self.best_perm = 0, np.inf, None
        self.hist, self.hist_n, self.it, self.t0 = [], [], 0, time.perf_counter()

    @property
    def exhausted(self):
        return self.nfev >= self.max_evals

    def __call__(self, p):
        if self.nfev >= self.max_evals:
            return np.inf
        self.nfev += 1
        c = float(self.cost(p))
        if c < self.best - 1e-12:
            self.best, self.best_perm = c, np.array(p).copy()
        return c

    def log(self):
        self.it += 1
        self.hist.append(self.best)
        self.hist_n.append(self.nfev)

    def result(self, **extra):
        return PermResult(self.name, self.best_perm, self.best, self.nfev, self.it,
                          time.perf_counter() - self.t0, self.hist, self.hist_n, extra)


def _two_opt(p, i, j):
    q = p.copy()
    q[i:j + 1] = q[i:j + 1][::-1]
    return q


def _random_move(p, rng):
    """Случайный ход: разворот отрезка (2-opt), перестановка двух клиентов или вставка."""
    n = len(p)
    i, j = sorted(rng.choice(n, 2, replace=False))
    r = rng.random()
    if r < 0.5:
        return _two_opt(p, i, j), ("2opt", int(p[i]), int(p[j]))
    if r < 0.75:
        q = p.copy()
        q[i], q[j] = q[j], q[i]
        return q, ("swap", int(p[i]), int(p[j]))
    q = list(p)
    g = q.pop(j)
    q.insert(i, g)
    return np.array(q), ("ins", int(p[j]), int(p[i]))


def annealing_perm(cost, n, max_evals=5000, seed=None, init=None, p0=0.8, t_end_ratio=1e-3,
                   moves_per_t=None) -> PermResult:
    """Имитация отжига: случайный ход принимается, если не ухудшает стоимость, иначе — с
    вероятностью exp(-Δ/T). T0 — по пробным ходам (доля p0), охлаждение геометрическое."""
    rng = make_rng(seed)
    ct = _Counter(cost, max_evals, "Имитация отжига")
    x = np.array(init) if init is not None else rng.permutation(n)
    fx = ct(x)
    if n < 2:
        ct.log()
        return ct.result(T0=0.0)
    d = []
    for _ in range(min(30, max(1, ct.max_evals // 20))):
        y, _ = _random_move(x, rng)
        fy = ct(y)
        if np.isfinite(fy) and fy > fx:
            d.append(fy - fx)
    T0 = (np.mean(d) / -np.log(p0)) if d else 1.0
    moves = moves_per_t or max(10, 5 * n)
    levels = max(1, (ct.max_evals - ct.nfev) // moves)
    q = t_end_ratio ** (1 / levels)
    T = T0
    temps = []
    while not ct.exhausted:
        for _ in range(moves):
            if ct.exhausted:
                break
            y, _ = _random_move(x, rng)
            fy = ct(y)
            if fy <= fx or rng.random() < np.exp(-(fy - fx) / max(T, 1e-300)):
                x, fx = y, fy
        temps.append(T)
        T *= q
        ct.log()
    return ct.result(T0=float(T0), temperatures=temps)


def ant_colony_perm(cost, n, eta, max_evals=5000, seed=None, n_ants=None, alpha=1.0, beta=2.0,
                    rho=0.3, elite=None) -> PermResult:
    """Муравьиная система. Узел 0 — депо, клиенты 1..n. Муравей стартует из депо и выбирает
    следующего клиента с вероятностью ~ tau^alpha * eta^beta (eta = 1/расстояние).
    Построенная перестановка оценивается cost() (с разбиением на рейсы). Феромон
    испаряется (1 - rho), каждый муравей добавляет 1/cost на свои рёбра, элитный — e/best."""
    rng = make_rng(seed)
    ct = _Counter(cost, max_evals, "Муравьиный алгоритм")
    m = n_ants or max(5, n)
    e = elite if elite is not None else float(m)
    tau = np.ones((n + 1, n + 1))
    W_eta = eta ** beta
    first = True
    while not ct.exhausted:
        ants = []
        weight = tau ** alpha * W_eta
        for _ in range(m):
            if ct.exhausted:
                break
            cur, left = 0, list(range(1, n + 1))
            perm = []
            while left:
                w = weight[cur, left]
                k = int(rng.choice(len(left), p=w / w.sum()))
                cur = left.pop(k)
                perm.append(cur)
            p = np.array(perm) - 1
            c = ct(p)
            ants.append((p, c))
        if first and ants:   # масштаб начального феромона
            tau[:] = m / np.mean([c for _, c in ants if np.isfinite(c)])
            first = False
        tau *= 1 - rho
        for p, c in ants:
            if np.isfinite(c):
                path = np.r_[0, p + 1, 0]
                np.add.at(tau, (path[:-1], path[1:]), 1.0 / c)
        if ct.best_perm is not None:
            path = np.r_[0, ct.best_perm + 1, 0]
            np.add.at(tau, (path[:-1], path[1:]), e / ct.best)
        ct.log()
    return ct.result(pheromone=tau)


def genetic_perm(cost, n, max_evals=5000, seed=None, pop_size=40, crossover="ox",
                 mutation="inversion", pc=0.9, pm=0.3, elite=2) -> PermResult:
    """ГА на перестановках: турнир, OX/PMX, мутация инверсией/обменом/вставкой, элитизм."""
    rng = make_rng(seed)
    ct = _Counter(cost, max_evals, "Генетический алгоритм")
    if n < 2:
        ct(np.arange(n))
        ct.log()
        return ct.result()
    cx, mut = PERM_CROSSOVER[crossover], PERM_MUTATION[mutation]
    P = [rng.permutation(n) for _ in range(pop_size)]
    F = np.array([ct(p) for p in P])
    ct.log()
    while not ct.exhausted:
        order = np.argsort(F)
        P = [P[i] for i in order]
        F = F[order]
        kids, kf = [p.copy() for p in P[:elite]], list(F[:elite])
        par = tournament(F, 2 * pop_size, rng, k=3)
        k = 0
        while len(kids) < pop_size:
            a, b = P[par[k % len(par)]], P[par[(k + 1) % len(par)]]
            k += 2
            c = cx(a, b, rng) if rng.random() < pc else a.copy()
            if rng.random() < pm:
                c = mut(c, rng)
            kids.append(c)
            kf.append(ct(c))
        P, F = kids, np.array(kf)
        ct.log()
    return ct.result(crossover=crossover, mutation=mutation)


def tabu_perm(cost, n, max_evals=5000, seed=None, n_candidates=30, tenure=None, init=None) -> PermResult:
    """Поиск с запретами: на итерации оценивается n_candidates случайных ходов, выполняется
    лучший разрешённый (даже ухудшающий). Запрещается снова менять ту же пару клиентов в
    течение tenure итераций; критерий стремления — новый рекорд."""
    rng = make_rng(seed)
    ct = _Counter(cost, max_evals, "Поиск с запретами")
    tenure = tenure or max(3, n // 2)
    x = np.array(init) if init is not None else rng.permutation(n)
    fx = ct(x)
    tabu: dict = {}
    it = 0
    while not ct.exhausted and n >= 2:
        best = None
        for _ in range(n_candidates):
            if ct.exhausted:
                break
            y, mv = _random_move(x, rng)
            fy = ct(y)
            key = (mv[0], min(mv[1], mv[2]), max(mv[1], mv[2]))
            if tabu.get(key, -1) >= it and fy >= ct.best:
                continue
            if best is None or fy < best[1]:
                best = (y, fy, key)
        if best is not None:
            x, fx, key = best
            tabu[key] = it + tenure
        it += 1
        ct.log()
    if n < 2:
        ct.log()
    return ct.result(tenure=tenure)


def exact_perm(cost, n, limit=9) -> PermResult:
    """Полный перебор перестановок (n <= limit) — эталон для проверки."""
    if n > limit:
        raise ValueError(f"Полный перебор ограничен {limit} клиентами")
    ct = _Counter(cost, 10 ** 9, "Полный перебор")
    for p in permutations(range(n)):
        ct(np.array(p))
    ct.log()
    return ct.result()


PERM_METHODS = {
    "sa": ("Имитация отжига", annealing_perm),
    "aco": ("Муравьиный алгоритм", ant_colony_perm),
    "ga": ("Генетический алгоритм", genetic_perm),
    "tabu": ("Поиск с запретами", tabu_perm),
}
