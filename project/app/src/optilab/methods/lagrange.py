"""Метод множителей Лагранжа для задач с ограничениями-равенствами

    f(x) -> extr,   g_i(x) = 0,  i = 1..m.

Шаги (как в методичке):
  1) нерегулярные точки: g(x) = 0 и градиенты g_i линейно зависимы;
  2) функция Лагранжа L(x, l) = f(x) + sum l_i g_i(x);
  3) частные производные dL/dx_j и dL/dl_i;
  4) система dL = 0;
  5) решение системы — собственный метод Ньютона с демпфированием из многих
     стартовых точек (библиотечные решатели не используются; SymPy нужен только
     для символьного дифференцирования и красивой записи формул);
  6) проверка ограничений;
  7) характер точек: проекция гессиана d2L/dx2 на касательное подпространство
     {h : J h = 0} и окаймлённая матрица Гессе (знаки последних n - m главных
     миноров), сравнение значений f среди кандидатов.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import sympy as sp

from .. import expr as E


@dataclass
class Candidate:
    x: np.ndarray
    lam: np.ndarray | None
    f: float
    kind: str                 # 'стационарная' или 'нерегулярная'
    nature: str = ""          # локальный min / max / седло / не определено
    eig: np.ndarray | None = None
    minors: list[float] = field(default_factory=list)
    label: str = ""           # глобальный max / min среди кандидатов
    pretty: str = ""          # точная запись (если удалось распознать)


@dataclass
class LagrangeResult:
    variables: list[str]
    f_latex: str
    g_latex: list[str]
    L_latex: str
    equations_latex: list[str]
    candidates: list[Candidate]
    irregular_checked: bool
    time: float
    n_starts: int
    newton_iters: int
    f_sym: object = None
    g_sym: list = field(default_factory=list)

    @property
    def maximum(self):
        c = [c for c in self.candidates if "max" in c.label]
        return c[0] if c else None

    @property
    def minimum(self):
        c = [c for c in self.candidates if "min" in c.label]
        return c[0] if c else None


def _newton(F, J, v0, tol=1e-12, max_iter=60):
    """Метод Ньютона с дроблением шага по норме невязки. Возвращает (v, ok, итерации)."""
    v = v0.astype(float)
    r = F(v)
    nr = np.linalg.norm(r)
    for k in range(max_iter):
        if not np.isfinite(nr):
            return v, False, k
        if nr < tol:
            return v, True, k
        Jv = J(v)
        try:
            step = np.linalg.solve(Jv, -r)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(Jv, -r, rcond=None)[0]
        a = 1.0
        while a > 1e-6:
            v_new = v + a * step
            r_new = F(v_new)
            n_new = np.linalg.norm(r_new)
            if np.isfinite(n_new) and n_new < (1 - 1e-4 * a) * nr:
                break
            a *= 0.5
        else:
            return v, nr < 1e-9, k
        v, r, nr = v_new, r_new, n_new
    return v, nr < 1e-9, max_iter


def _unique(points, tol=1e-6):
    out = []
    for p in points:
        if all(np.linalg.norm(p - q) > tol * (1 + np.linalg.norm(q)) for q in out):
            out.append(p)
    return out


def _pretty(values):
    res = []
    for v in values:
        if abs(v) < 1e-10:
            res.append("0")
            continue
        s = sp.nsimplify(float(v), [sp.sqrt(2), sp.sqrt(3), sp.sqrt(5), sp.sqrt(6), sp.sqrt(7),
                                     sp.sqrt(10), sp.sqrt(11), sp.sqrt(14)],
                         tolerance=1e-9, rational=False)
        if abs(float(s) - v) > 1e-7 or len(str(s)) > 18:
            res.append(f"{v:.6g}")
        else:
            res.append(sp.sstr(s))
    return res


def classify(H, Jg, m):
    """Характер точки по гессиану функции Лагранжа H (n x n) и матрице Якоби
    ограничений Jg (m x n). Возвращает (вывод, собственные числа на касательном
    подпространстве, главные миноры окаймлённой матрицы)."""
    n = H.shape[0]
    # базис касательного подпространства: ядро Jg
    _, s, Vt = np.linalg.svd(Jg)
    rank = int(np.sum(s > 1e-10))
    Z = Vt[rank:].T
    if Z.shape[1] == 0:
        return "единственная допустимая точка (касательное пространство пусто)", np.array([]), []
    eig = np.linalg.eigvalsh(Z.T @ H @ Z)
    tol = 1e-8 * max(1.0, np.max(np.abs(eig)))
    if np.all(eig > tol):
        nature = "локальный минимум"
    elif np.all(eig < -tol):
        nature = "локальный максимум"
    elif np.any(eig > tol) and np.any(eig < -tol):
        nature = "не экстремум (седло)"
    else:
        nature = "достаточное условие 2-го порядка не применимо (вырождение)"
    # окаймлённая матрица Гессе B = [[0, Jg], [Jg^T, H]]
    B = np.block([[np.zeros((m, m)), Jg], [Jg.T, H]])
    minors = [float(np.linalg.det(B[:k, :k])) for k in range(2 * m + 1, n + m + 1)]
    return nature, eig, minors


def solve_lagrange(f: str, constraints: list[str], variables: list[str] | None = None,
                   n_starts: int = 300, box: float = 10.0, seed: int = 0) -> LagrangeResult:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    if not constraints:
        raise ValueError("Задайте хотя бы одно ограничение-равенство")
    names = variables or E.variables_of(f, *constraints)
    fe = E.parse(f, names)
    ge = [E.parse_equation(g, names) for g in constraints]
    fs, X = fe.to_sympy()
    gs = [g.to_sympy()[0] for g in ge]
    n, m = len(X), len(gs)
    if m >= n:
        raise ValueError("Число ограничений должно быть меньше числа переменных")
    lam = sp.symbols(f"lambda_1:{m + 1}", real=True)
    L = fs + sum(l * g for l, g in zip(lam, gs))
    V = list(X) + list(lam)
    eqs = [sp.diff(L, v) for v in V]
    Jsys = sp.Matrix(eqs).jacobian(V)
    F_num = sp.lambdify([V], eqs, "numpy")
    J_num = sp.lambdify([V], Jsys, "numpy")
    Hx = sp.hessian(L, X)
    Jg = sp.Matrix(gs).jacobian(X)
    H_num = sp.lambdify([V], Hx, "numpy")
    Jg_num = sp.lambdify([X], Jg, "numpy")
    f_num = sp.lambdify([X], fs, "numpy")
    g_num = sp.lambdify([X], gs, "numpy")
    Fv = lambda v: np.asarray(F_num(v), dtype=float).ravel()
    Jv = lambda v: np.asarray(J_num(v), dtype=float).reshape(n + m, n + m)

    # 4-6) стационарные точки функции Лагранжа
    sols, total_it = [], 0
    for _ in range(n_starts):
        v0 = np.r_[rng.uniform(-box, box, n), rng.uniform(-box, box, m)]
        with np.errstate(all="ignore"):
            v, ok, k = _newton(Fv, Jv, v0)
        total_it += k
        if ok and np.all(np.abs(np.asarray(g_num(v[:n]), float)) < 1e-8):
            sols.append(v)

    # 1) нерегулярные точки. Используется система Фрица Джона
    #    l0 grad f + sum l_i grad g_i = 0,  g = 0,  l0^2 + |l|^2 = 1
    # (квадратная: n + m + 1 уравнений и неизвестных). Её решения с l0 = 0 — это в
    # точности точки множества g = 0, где градиенты ограничений линейно зависимы.
    l0 = sp.Symbol("lambda_0", real=True)
    FJ = [l0 * sp.diff(fs, xv) + sum(l * sp.diff(g, xv) for l, g in zip(lam, gs)) for xv in X]
    FJ += list(gs) + [l0 ** 2 + sum(l ** 2 for l in lam) - 1]
    U = list(X) + [l0] + list(lam)
    FJ_num = sp.lambdify([U], FJ, "numpy")
    JFJ_num = sp.lambdify([U], sp.Matrix(FJ).jacobian(U), "numpy")
    Rv = lambda v: np.asarray(FJ_num(v), float).ravel()
    JRv = lambda v: np.asarray(JFJ_num(v), float).reshape(n + m + 1, n + m + 1)
    irr = []
    for _ in range(n_starts):
        w0 = np.r_[rng.uniform(-box, box, n), rng.normal(size=m + 1)]
        with np.errstate(all="ignore"):
            w, ok, k = _newton(Rv, JRv, w0, max_iter=200)
        if ok and abs(w[n]) < 1e-6:
            irr.append(w[:n])

    def regular_at(x):
        Jx = np.asarray(Jg_num(x), float).reshape(m, n)
        return np.linalg.matrix_rank(Jx, tol=1e-6) == m

    def snap(x):
        """Округление почти целых координат (решения в вырожденных точках сходятся
        медленно), если ограничения при этом выполняются."""
        y = np.where(np.abs(x - np.round(x)) < 1e-5, np.round(x), x)
        return y if np.all(np.abs(np.asarray(g_num(y), float)) < 1e-8) else x

    cands: list[Candidate] = []

    def find(x):
        for c in cands:
            if np.linalg.norm(x - c.x) < 1e-4 * (1 + np.linalg.norm(c.x)):
                return c
        return None

    for v in sols:
        x = snap(v[:n])
        if find(x) is not None:
            continue
        l = v[n:]
        l = np.where(np.abs(l - np.round(l)) < 1e-7, np.round(l), l) + 0.0
        if regular_at(x):
            H = np.asarray(H_num(np.r_[x, l]), float).reshape(n, n)
            Jx = np.asarray(Jg_num(x), float).reshape(m, n)
            nature, eig, minors = classify(H, Jx, m)
            cands.append(Candidate(x=x, lam=l, f=float(f_num(x)) + 0.0, kind="стационарная",
                                   nature=nature, eig=eig, minors=minors))
        else:
            cands.append(Candidate(x=x, lam=None, f=float(f_num(x)) + 0.0,
                                   kind="стационарная и нерегулярная",
                                   nature="нерегулярная точка: достаточные условия неприменимы, "
                                          "характер — по сравнению значений"))
    for x in irr:
        x = snap(x)
        c = find(x)
        if c is not None:
            if "нерегулярная" not in c.kind:
                c.kind = "стационарная и нерегулярная"
                c.nature = ("нерегулярная точка: достаточные условия неприменимы, "
                            "характер — по сравнению значений")
            continue
        cands.append(Candidate(x=x, lam=None, f=float(f_num(x)) + 0.0, kind="нерегулярная",
                               nature="условие Лагранжа неприменимо — исследуется сравнением "
                                      "значений и вдоль ограничения"))
    cands.sort(key=lambda c: -c.f)
    if cands:
        fmax = max(c.f for c in cands)
        fmin = min(c.f for c in cands)
        for c in cands:
            tags = []
            if abs(c.f - fmax) < 1e-9 * (1 + abs(fmax)):
                tags.append("наибольшее f (max)")
            if abs(c.f - fmin) < 1e-9 * (1 + abs(fmin)):
                tags.append("наименьшее f (min)")
            c.label = ", ".join(tags)
            c.pretty = "(" + ", ".join(_pretty(c.x)) + ")"

    lat = sp.latex
    eq_l = [f"\\frac{{\\partial L}}{{\\partial {lat(v)}}} = {lat(sp.simplify(e))} = 0"
            for v, e in zip(V, eqs)]
    return LagrangeResult(
        variables=names, f_latex=lat(fs), g_latex=[f"{lat(g)} = 0" for g in gs],
        L_latex=lat(L), equations_latex=eq_l, candidates=cands, irregular_checked=True,
        time=time.perf_counter() - t0, n_starts=n_starts, newton_iters=total_it,
        f_sym=fs, g_sym=gs,
    )
