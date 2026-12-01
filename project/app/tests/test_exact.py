"""Сверка с эталонами: SciPy, полный перебор."""
import json
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import linprog, minimize

from optilab import expr as E
from optilab.methods.dp import all_optimal_plans, allocate_resource, brute_force
from optilab.methods.lagrange import solve_lagrange
from optilab.methods.simplex import simplex
from optilab.methods.tsp import (TSP_METHODS, distance_matrix, held_karp, nearest_neighbor,
                                 tour_length, two_opt)

VARIANTS = json.loads((Path(__file__).resolve().parents[1] / "data" / "lagrange_variants.json")
                      .read_text(encoding="utf-8"))

# ----------------------------------------------------------------- Лагранж


def _slsqp_extrema(f, gs):
    names = E.variables_of(f, *gs)
    fe = E.parse(f, names)
    ge = [E.parse_equation(g, names) for g in gs]
    cons = [{"type": "eq", "fun": (lambda x, g=g: g.vec(x))} for g in ge]
    rng = np.random.default_rng(0)
    lo, hi = np.inf, -np.inf
    for _ in range(80):
        x0 = rng.uniform(-4, 4, len(names))
        for sgn in (1, -1):
            r = minimize(lambda x: sgn * fe.vec(x), x0, constraints=cons, method="SLSQP",
                         options={"ftol": 1e-12, "maxiter": 500})
            if r.success and all(abs(g.vec(r.x)) < 1e-7 for g in ge):
                v = fe.vec(r.x)
                lo, hi = min(lo, v), max(hi, v)
    return lo, hi


@pytest.mark.parametrize("v", VARIANTS, ids=[f"variant{v['n']}" for v in VARIANTS])
def test_lagrange_variants_match_slsqp(v):
    res = solve_lagrange(v["f"], v["g"], n_starts=200)
    lo, hi = _slsqp_extrema(v["f"], v["g"])
    # SLSQP в нерегулярных (вырожденных) точках сходится неточно — допуск 1e-4
    assert res.maximum.f == pytest.approx(hi, abs=1e-4)
    assert res.minimum.f == pytest.approx(lo, abs=1e-4)
    assert res.maximum.f >= hi - 1e-9 and res.minimum.f <= lo + 1e-4
    for c in res.candidates:  # все кандидаты допустимы
        g = [E.parse_equation(s, res.variables).vec(c.x) for s in v["g"]]
        assert np.all(np.abs(g) < 1e-7)


def test_lagrange_known_answers():
    r = solve_lagrange("2*x + y", ["x^2 + y^2 = 5"])
    assert r.maximum.pretty == "(2, 1)" and r.minimum.pretty == "(-2, -1)"
    assert r.maximum.nature == "локальный максимум"
    assert r.maximum.lam[0] == pytest.approx(-0.5)
    # вариант 18: минимум достигается в нерегулярной точке (0, 0)
    r = solve_lagrange("f(x, y) = x", ["y^2 = x^3*(1 - x)"])
    assert r.minimum.kind == "нерегулярная" and np.allclose(r.minimum.x, 0)
    # окаймлённый гессиан: для 2 переменных и 1 ограничения знак минора -> характер
    r = solve_lagrange("x^2 + y^2", ["x + y = 2"])
    c = r.candidates[0]
    assert c.nature == "локальный минимум" and c.minors[-1] < 0  # (-1)^m, m = 1


# ----------------------------------------------------------------- симплекс


def _random_lp(rng, m, n):
    A = rng.integers(-3, 6, (m, n)).astype(float)
    b = rng.integers(-2, 12, m).astype(float)
    senses = list(rng.choice(["<=", ">=", "="], m, p=[0.6, 0.25, 0.15]))
    c = rng.integers(-4, 7, n).astype(float)
    return c, A, senses, b


def _scipy(c, A, senses, b, maximize):
    A_ub = [(-1 if s == ">=" else 1) * a for a, s in zip(A, senses) if s != "="]
    b_ub = [(-1 if s == ">=" else 1) * v for v, s in zip(b, senses) if s != "="]
    A_eq = [a for a, s in zip(A, senses) if s == "="]
    b_eq = [v for v, s in zip(b, senses) if s == "="]
    return linprog(-c if maximize else c, A_ub=A_ub or None, b_ub=b_ub or None,
                   A_eq=A_eq or None, b_eq=b_eq or None, method="highs")


def test_simplex_random_vs_scipy():
    rng = np.random.default_rng(42)
    status_map = {0: "optimal", 2: "infeasible", 3: "unbounded"}
    seen = set()
    for _ in range(200):
        m, n = rng.integers(2, 6), rng.integers(2, 6)
        c, A, s, b = _random_lp(rng, m, n)
        mx = bool(rng.integers(2))
        res = simplex(c, A, s, b, maximize=mx)
        ref = _scipy(c, A, s, b, mx)
        assert res.status == status_map[ref.status]
        seen.add(res.status)
        if res.status == "optimal":
            assert res.f == pytest.approx(-ref.fun if mx else ref.fun, abs=1e-6)
            for a, sn, v in zip(A, s, b):  # допустимость
                lhs = a @ res.x
                assert (lhs <= v + 1e-7) if sn == "<=" else (lhs >= v - 1e-7) if sn == ">=" \
                    else abs(lhs - v) < 1e-7
            assert np.all(res.x >= -1e-9)
    assert seen == {"optimal", "infeasible", "unbounded"}


def test_simplex_duals():
    rng = np.random.default_rng(7)
    for _ in range(30):
        A = rng.integers(0, 6, (3, 4)).astype(float) + 0.5
        b = rng.integers(5, 20, 3).astype(float)
        c = rng.integers(1, 9, 4).astype(float)
        res = simplex(c, A, ["<="] * 3, b, maximize=True)
        ref = linprog(-c, A_ub=A, b_ub=b, method="highs")
        assert res.f == pytest.approx(-ref.fun, abs=1e-7)
        assert np.allclose(res.duals, -ref.ineqlin.marginals, atol=1e-7)


# ----------------------------------------------------------------- ДП


def test_dp_textbook_example():
    income = [[0, 3, 5, 6, 7], [0, 2, 5, 7, 8], [0, 1, 4, 6, 9]]
    opt, plan, value, actions = allocate_resource(income, 4)
    assert opt == 10 and plan == [1, 3, 0]
    assert value[1] == [0, 2, 5, 7, 9] and value[0] == [0, 3, 5, 8, 10]
    assert set(all_optimal_plans(actions, 4)) == {(1, 3, 0), (2, 2, 0)}


@pytest.mark.parametrize("full", [True, False])
def test_dp_vs_brute_force(full):
    rng = np.random.default_rng(3)
    for _ in range(40):
        n, R = int(rng.integers(1, 5)), int(rng.integers(0, 7))
        income = [list(rng.integers(0, 10, R + 1)) for _ in range(n)]
        opt, plan, _, actions = allocate_resource(income, R, full=full)
        bf, plans = brute_force(income, R, full=full)
        assert opt == bf
        assert set(all_optimal_plans(actions, R)) == set(plans)


def test_dp_edge_cases():
    assert allocate_resource([[0]], 0)[0] == 0
    assert allocate_resource([[0, 0, 0]], 2)[1] == [2]
    with pytest.raises(ValueError):
        allocate_resource([[0, 1]], -1)
    with pytest.raises(ValueError):
        allocate_resource([[0, 1]], 3)


# ----------------------------------------------------------------- коммивояжёр


def test_held_karp_vs_brute_force():
    rng = np.random.default_rng(0)
    for n in (4, 6, 8, 9):
        D = distance_matrix(rng.random((n, 2)))
        best = min(tour_length((0,) + p, D) for p in permutations(range(1, n)))
        hk = held_karp(D)
        assert hk.length == pytest.approx(best)
        assert sorted(hk.tour) == list(range(n))
        assert tour_length(hk.tour, D) == pytest.approx(hk.length)


@pytest.mark.parametrize("key", list(TSP_METHODS))
def test_tsp_metaheuristics(key):
    rng = np.random.default_rng(11)
    hits = 0
    for trial in range(4):
        D = distance_matrix(rng.random((11, 2)) * 100)
        opt = held_karp(D).length
        r = TSP_METHODS[key][1](D, max_evals=15000, seed=trial)
        assert sorted(r.tour) == list(range(11))
        assert tour_length(r.tour, D) == pytest.approx(r.length)
        assert r.length >= opt - 1e-9
        hits += abs(r.length - opt) < 1e-6
    assert hits >= 3, (key, hits)


def test_two_opt_improves_nn():
    D = distance_matrix(np.random.default_rng(5).random((30, 2)))
    nn = nearest_neighbor(D)
    t = two_opt(nn.tour, D)
    assert tour_length(t, D) <= nn.length + 1e-12
