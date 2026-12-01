"""Двухфазный симплекс-метод (табличная форма, правило Бленда против зацикливания).

Задача:  c^T x -> max (или min),  a_i^T x {<=, >=, =} b_i,  x >= 0.

Этапы (как в лекции 1):
  1) приведение к каноническому виду: b_i >= 0 (умножение строки на -1),
     добавление балансовых переменных (+s для <=, -s для >=);
  2) вспомогательная задача: искусственные переменные в строках без базиса,
     минимизация их суммы;
  3) её решение симплекс-методом; если минимум > 0 — допустимых решений нет;
  4) переход к основной задаче: искусственные переменные выводятся из базиса;
  5) решение основной задачи; если в ведущем столбце нет положительных элементов —
     целевая функция не ограничена.
Сохраняются все симплекс-таблицы, чтобы сравнивать с ручным решением.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SimplexResult:
    status: str                      # 'optimal' | 'infeasible' | 'unbounded'
    x: np.ndarray | None
    f: float | None
    iterations: int
    tableaux: list[dict] = field(default_factory=list)
    message: str = ""
    duals: np.ndarray | None = None


def _pivot(T, r, c):
    T[r] /= T[r, c]
    for i in range(T.shape[0]):
        if i != r and T[i, c] != 0:
            T[i] -= T[i, c] * T[r]


def _run(T, basis, cols_allowed, log, phase, names, tol=1e-10, max_iter=5000):
    """Минимизация: последняя строка T — оценки (приведённые стоимости) d_j,
    T[-1, -1] = -значение цели. Ведущий столбец — первый j с d_j < 0 (Бленд)."""
    it = 0
    while it < max_iter:
        d = T[-1, :-1]
        enter = next((j for j in cols_allowed if d[j] < -tol), None)
        log.append({"phase": phase, "T": T.copy(), "basis": list(basis), "names": names,
                    "enter": enter, "leave": None})
        if enter is None:
            return "optimal", it
        col = T[:-1, enter]
        pos = col > tol
        if not pos.any():
            return "unbounded", it
        ratios = np.where(pos, T[:-1, -1] / np.where(pos, col, 1), np.inf)
        rmin = ratios.min()
        cand = [i for i in range(len(basis)) if pos[i] and ratios[i] <= rmin + tol]
        leave = min(cand, key=lambda i: basis[i])  # Бленд: наименьший индекс
        log[-1]["leave"] = leave
        _pivot(T, leave, enter)
        basis[leave] = enter
        it += 1
    return "iteration_limit", it


def simplex(c, A, senses, b, maximize=True, tol=1e-10) -> SimplexResult:
    c = np.asarray(c, float)
    A = np.atleast_2d(np.asarray(A, float))
    b = np.asarray(b, float).copy()
    senses = list(senses)
    m, n = A.shape
    A = A.copy()
    # 1) b >= 0
    for i in range(m):
        if b[i] < 0:
            A[i] *= -1
            b[i] *= -1
            senses[i] = {"<=": ">=", ">=": "<=", "=": "="}[senses[i]]
    names = [f"x{j + 1}" for j in range(n)]
    cols = [A]
    slack_basis = {}
    k = 0
    for i, s in enumerate(senses):
        if s in ("<=", ">="):
            col = np.zeros((m, 1))
            col[i] = 1.0 if s == "<=" else -1.0
            cols.append(col)
            names.append(f"s{k + 1}")
            if s == "<=":
                slack_basis[i] = n + k
            k += 1
    n_slack = k
    art_rows = [i for i in range(m) if i not in slack_basis]
    for j, i in enumerate(art_rows):
        col = np.zeros((m, 1))
        col[i] = 1.0
        cols.append(col)
        names.append(f"a{j + 1}")
    M = np.hstack(cols)
    N = M.shape[1]
    n_art = len(art_rows)
    art_cols = list(range(n + n_slack, N))
    basis = [slack_basis.get(i, None) for i in range(m)]
    for j, i in enumerate(art_rows):
        basis[i] = n + n_slack + j
    T = np.zeros((m + 1, N + 1))
    T[:m, :N] = M
    T[:m, -1] = b
    log: list[dict] = []
    total = 0
    # 2-3) вспомогательная задача: min sum a_j
    if n_art:
        T[-1, art_cols] = 1.0
        for i in art_rows:
            T[-1] -= T[i]
        st, it = _run(T, basis, list(range(N)), log, 1, names, tol)
        total += it
        if -T[-1, -1] > 1e-8:
            return SimplexResult("infeasible", None, None, total, log,
                                 "Допустимых решений нет: минимум вспомогательной задачи > 0")
        # 4) вывод искусственных переменных из базиса
        for r in range(m):
            if basis[r] in art_cols:
                nz = [j for j in range(n + n_slack) if abs(T[r, j]) > tol]
                if nz:
                    _pivot(T, r, nz[0])
                    basis[r] = nz[0]
    # 5) основная задача (минимизируем -c^T x при максимизации)
    cost = np.zeros(N)
    cost[:n] = -c if maximize else c
    T[-1] = 0
    T[-1, :N] = cost
    for r in range(m):
        if basis[r] is not None and cost[basis[r]] != 0:
            T[-1] -= cost[basis[r]] * T[r]
    allowed = list(range(n + n_slack))
    st, it = _run(T, basis, allowed, log, 2, names, tol)
    total += it
    if st == "unbounded":
        return SimplexResult("unbounded", None, None, total, log,
                             "Целевая функция не ограничена на допустимом множестве")
    x = np.zeros(N)
    for r in range(m):
        if basis[r] is not None:
            x[basis[r]] = T[r, -1]
    val = float(c @ x[:n])
    # двойственные оценки (теневые цены) ограничений-неравенств по столбцам балансовых
    duals = None
    if n_slack:
        d = T[-1, n:n + n_slack].copy()
        duals = d if maximize else -d
    return SimplexResult("optimal", x[:n], val, total, log, "Найдено оптимальное решение", duals)
