"""Задача коммивояжёра (TSP): муравьиный алгоритм, поиск с запретами, генетический
алгоритм, имитация отжига + эталоны: ближайший сосед, 2-opt и точный метод
динамического программирования Хелда–Карпа.

Маршрут — перестановка городов, замкнутая (после последнего — возврат в первый).
Бюджет `max_evals` считается в оценках маршрутов: полная длина маршрута или
приращение длины одного хода 2-opt — это одна оценка.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..core import make_rng
from .operators import PERM_CROSSOVER, PERM_MUTATION, tournament


@dataclass
class TSPResult:
    method: str
    tour: np.ndarray
    length: float
    nfev: int
    nit: int
    time: float
    history: list[float] = field(default_factory=list)
    history_nfev: list[int] = field(default_factory=list)
    extra: dict = field(default_factory=dict)


def distance_matrix(points: np.ndarray, factor: float = 1.0) -> np.ndarray:
    d = points[:, None, :] - points[None, :, :]
    return factor * np.sqrt((d ** 2).sum(-1))


def tour_length(tour, D) -> float:
    t = np.asarray(tour)
    return float(D[t, np.roll(t, -1)].sum())


def rotate_to(tour, start=0):
    t = np.asarray(tour)
    k = int(np.where(t == start)[0][0])
    return np.r_[t[k:], t[:k]]


class _Clock:
    def __init__(self, name, max_evals):
        self.name, self.max_evals, self.nfev = name, max_evals, 0
        self.best_len, self.best_tour = np.inf, None
        self.hist, self.hist_n, self.t0, self.it = [], [], time.perf_counter(), 0

    @property
    def exhausted(self):
        return self.nfev >= self.max_evals

    def offer(self, tour, length):
        if length < self.best_len - 1e-12:
            self.best_len, self.best_tour = float(length), np.array(tour).copy()

    def log(self):
        self.it += 1
        self.hist.append(self.best_len)
        self.hist_n.append(self.nfev)

    def result(self, **extra):
        return TSPResult(self.name, rotate_to(self.best_tour), self.best_len, self.nfev, self.it,
                         time.perf_counter() - self.t0, self.hist, self.hist_n, extra)


# ------------------------------------------------------------------ эвристики


def nearest_neighbor(D, start=0) -> TSPResult:
    t0 = time.perf_counter()
    n = len(D)
    tour, used = [start], np.zeros(n, bool)
    used[start] = True
    for _ in range(n - 1):
        d = np.where(used, np.inf, D[tour[-1]])
        nxt = int(np.argmin(d))
        tour.append(nxt)
        used[nxt] = True
    L = tour_length(tour, D)
    return TSPResult("Ближайший сосед", np.array(tour), L, n, 1, time.perf_counter() - t0,
                     [L], [n])


def two_opt_deltas(tour, D):
    """Матрица приращений длины для всех ходов 2-opt (i < j): разворот tour[i+1..j]."""
    t = np.asarray(tour)
    a, b = t, np.roll(t, -1)
    dab = D[a, b]
    delta = D[a[:, None], a[None, :]] + D[b[:, None], b[None, :]] - dab[:, None] - dab[None, :]
    n = len(t)
    iu = np.triu(np.ones((n, n), bool), 2)
    iu[0, n - 1] = False  # ребро (0, n-1) соседнее с ребром (n-1, 0)
    return np.where(iu, delta, np.inf)


def two_opt(tour, D, max_passes=1000):
    t = np.array(tour)
    for _ in range(max_passes):
        delta = two_opt_deltas(t, D)
        i, j = np.unravel_index(np.argmin(delta), delta.shape)
        if delta[i, j] >= -1e-12:
            break
        t[i + 1:j + 1] = t[i + 1:j + 1][::-1]
    return t


def held_karp(D) -> TSPResult:
    """Точное решение динамическим программированием (Хелд–Карп), O(2^n n^2).
    Функция Беллмана: C(S, j) — длина кратчайшего пути из города 0, который проходит
    все города множества S и заканчивается в j ∈ S:
        C({j}, j) = d(0, j),   C(S, j) = min_{k ∈ S\\{j}} C(S\\{j}, k) + d(k, j),
        ответ = min_j C(все, j) + d(j, 0)."""
    t0 = time.perf_counter()
    n = len(D)
    if n > 17:
        raise ValueError("Метод Хелда–Карпа здесь ограничен 17 городами")
    if n <= 3:
        tour = np.arange(n)
        return TSPResult("Хелд–Карп (ДП, точно)", tour, tour_length(tour, D), 1, 1,
                         time.perf_counter() - t0)
    m = n - 1
    Dm = D[1:, 1:]
    full = (1 << m) - 1
    C = np.full((1 << m, m), np.inf)
    P = np.full((1 << m, m), -1, dtype=np.int16)
    for j in range(m):
        C[1 << j, j] = D[0, j + 1]
    bits = np.arange(m)
    for mask in range(1, 1 << m):
        J = bits[(mask >> bits) & 1 == 1]
        if J.size < 2:
            continue
        prev = mask ^ (1 << J)                  # S \ {j} для каждого j
        cand = C[prev] + Dm[:, J].T             # (|J|, m): C(S\{j}, k) + d(k, j)
        k = np.argmin(cand, axis=1)
        C[mask, J] = cand[np.arange(J.size), k]
        P[mask, J] = k
    last = C[full] + D[1:, 0]
    j = int(np.argmin(last))
    L = float(last[j])
    path, mask = [], full
    while j >= 0:
        path.append(j + 1)
        pj = int(P[mask, j])
        mask ^= 1 << j
        j = pj
    tour = np.array([0] + path[::-1])
    return TSPResult("Хелд–Карп (ДП, точно)", tour, L, m * (1 << m), 1, time.perf_counter() - t0,
                     [L], [m * (1 << m)])


# ------------------------------------------------------------------ метаэвристики


def ant_colony_tsp(D, max_evals=20000, seed=None, n_ants=None, alpha=1.0, beta=3.0,
                   rho=0.5, elite_weight=None, local_search=False) -> TSPResult:
    """Муравьиная система с элитным муравьём (Дориго).
    Вероятность перехода i -> j:  p_ij ~ tau_ij^alpha * (1/d_ij)^beta  (j ещё не посещён).
    После итерации феромон испаряется tau <- (1 - rho) tau, каждый муравей откладывает
    1/L_k на рёбра своего маршрута, элитный (лучший найденный) — e/L_best."""
    rng = make_rng(seed)
    n = len(D)
    m = n_ants or n
    e = elite_weight if elite_weight is not None else float(n)
    ck = _Clock("Муравьиный алгоритм", max_evals)
    eta = 1.0 / (D + np.eye(n) + 1e-12)
    nn = nearest_neighbor(D)
    tau0 = m / nn.length
    tau = np.full((n, n), tau0)
    while not ck.exhausted:
        weight = (tau ** alpha) * (eta ** beta)
        tours = np.empty((m, n), dtype=int)
        lengths = np.empty(m)
        for a in range(m):
            start = int(rng.integers(n))
            visited = np.zeros(n, bool)
            visited[start] = True
            tour = [start]
            for _ in range(n - 1):
                w = np.where(visited, 0.0, weight[tour[-1]])
                nxt = int(rng.choice(n, p=w / w.sum()))
                tour.append(nxt)
                visited[nxt] = True
            tour = np.array(tour)
            if local_search:
                tour = two_opt(tour, D, max_passes=n)
            tours[a] = tour
            lengths[a] = tour_length(tour, D)
            ck.nfev += 1 + (n if local_search else 0)
            ck.offer(tour, lengths[a])
        tau *= (1 - rho)
        for a in range(m):
            t = tours[a]
            np.add.at(tau, (t, np.roll(t, -1)), 1.0 / lengths[a])
        bt = ck.best_tour
        np.add.at(tau, (bt, np.roll(bt, -1)), e / ck.best_len)
        tau = np.maximum(tau, tau.T)  # симметричная задача
        ck.log()
    return ck.result(pheromone=tau)


def tabu_tsp(D, max_evals=20000, seed=None, tenure=None, start=None) -> TSPResult:
    """Поиск с запретами на окрестности 2-opt. Запрещается вновь добавлять удалённые
    рёбра в течение tenure итераций; критерий стремления — новый рекорд."""
    rng = make_rng(seed)
    n = len(D)
    tenure = tenure or max(5, n // 3)
    ck = _Clock("Поиск с запретами", max_evals)
    t = np.array(start) if start is not None else nearest_neighbor(D, int(rng.integers(n))).tour
    L = tour_length(t, D)
    ck.offer(t, L)
    T = np.zeros((n, n), dtype=int)
    it = 0
    n_moves = n * (n - 3) // 2
    while not ck.exhausted:
        delta = two_opt_deltas(t, D)
        b = np.roll(t, -1)
        tabu = (T[t[:, None], t[None, :]] > it) | (T[b[:, None], b[None, :]] > it)
        aspire = L + delta < ck.best_len - 1e-12
        allowed = np.where(tabu & ~aspire, np.inf, delta)
        ck.nfev += n_moves
        i, j = np.unravel_index(np.argmin(allowed), allowed.shape)
        if not np.isfinite(allowed[i, j]):
            T[:] = 0
            ck.log()
            it += 1
            continue
        a_, b_, c_, d_ = t[i], t[(i + 1) % n], t[j], t[(j + 1) % n]
        T[a_, b_] = T[b_, a_] = T[c_, d_] = T[d_, c_] = it + tenure
        t[i + 1:j + 1] = t[i + 1:j + 1][::-1]
        L += allowed[i, j]
        ck.offer(t, L)
        it += 1
        ck.log()
    return ck.result(tenure=tenure)


def genetic_tsp(D, max_evals=20000, seed=None, pop_size=100, crossover="ox",
                mutation="inversion", pc=0.9, pm=0.3, elite=2) -> TSPResult:
    rng = make_rng(seed)
    n = len(D)
    cx, mut = PERM_CROSSOVER[crossover], PERM_MUTATION[mutation]
    ck = _Clock("Генетический алгоритм", max_evals)
    P = np.array([rng.permutation(n) for _ in range(pop_size)])
    F = np.array([tour_length(p, D) for p in P])
    ck.nfev += pop_size
    for p, f in zip(P, F):
        ck.offer(p, f)
    ck.log()
    while not ck.exhausted:
        order = np.argsort(F)
        P, F = P[order], F[order]
        kids = [P[i].copy() for i in range(elite)]
        par = tournament(F, 2 * pop_size, rng, k=3)
        k = 0
        while len(kids) < pop_size:
            a, b = P[par[k]], P[par[k + 1]]
            k += 2
            c = cx(a, b, rng) if rng.random() < pc else a.copy()
            if rng.random() < pm:
                c = mut(c, rng)
            kids.append(c)
        P = np.array(kids)
        F = np.r_[F[:elite], [tour_length(p, D) for p in P[elite:]]]
        ck.nfev += pop_size - elite
        i = int(np.argmin(F))
        ck.offer(P[i], F[i])
        ck.log()
    return ck.result(crossover=crossover, mutation=mutation)


def annealing_tsp(D, max_evals=20000, seed=None, p0=0.8, t_end_ratio=1e-3,
                  moves_per_t=None) -> TSPResult:
    """Имитация отжига, ход — 2-opt (разворот случайного отрезка)."""
    rng = make_rng(seed)
    n = len(D)
    ck = _Clock("Имитация отжига", max_evals)
    t = rng.permutation(n)
    L = tour_length(t, D)
    ck.nfev += 1
    ck.offer(t, L)

    def rand_move():
        i, j = sorted(rng.choice(n, 2, replace=False))
        if i == 0 and j == n - 1:
            j -= 1
        a, b, c, d = t[i], t[(i + 1) % n], t[j], t[(j + 1) % n]
        return i, j, D[a, c] + D[b, d] - D[a, b] - D[c, d]

    deltas = [max(0.0, rand_move()[2]) for _ in range(50)]
    ck.nfev += 50
    pos = [d for d in deltas if d > 0]
    T0 = (np.mean(pos) / -np.log(p0)) if pos else 1.0
    moves = moves_per_t or 10 * n
    q = t_end_ratio ** (1.0 / max(1, (max_evals - ck.nfev) // moves))
    T = T0
    while not ck.exhausted:
        for _ in range(moves):
            if ck.exhausted:
                break
            i, j, d = rand_move()
            ck.nfev += 1
            if d < 0 or rng.random() < np.exp(-d / T):
                t[i + 1:j + 1] = t[i + 1:j + 1][::-1]
                L += d
                ck.offer(t, L)
        T *= q
        ck.log()
    return ck.result(T0=T0)


TSP_METHODS = {
    "aco": ("Муравьиный алгоритм", ant_colony_tsp),
    "tabu": ("Поиск с запретами", tabu_tsp),
    "ga": ("Генетический алгоритм", genetic_tsp),
    "sa": ("Имитация отжига", annealing_tsp),
}
