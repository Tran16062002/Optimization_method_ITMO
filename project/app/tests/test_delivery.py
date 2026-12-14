"""Тесты модели доставки: малые примеры с известным ответом, допустимость, валидация."""
import copy
import json
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest

from optilab.delivery import vrp
from optilab.delivery.data import InputError, load, validate
from optilab.delivery.model import Model
from optilab.delivery.pipeline import solve_all
from optilab.methods.lagrange_separable import eoq_lagrange
from optilab.methods.simplex import simplex

DATA = Path(__file__).resolve().parents[1] / "data" / "delivery.json"


@pytest.fixture(scope="module")
def data():
    return load(DATA)


# ------------------------------------------------ малые примеры из docs/02_formulation.md


def test_transport_example_by_hand():
    """2 источника × 2 склада: a = (100, 80), b = (90, 60), c = [[2, 4], [3, 1]].
    Вручную: склад 1 — от источника 1 (90 · 2), склад 2 — от источника 2 (60 · 1), итого 240."""
    c = [2, 4, 3, 1]
    A = [[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0], [0, 1, 0, 1]]
    res = simplex(c, A, ["<=", "<=", "=", "="], [100, 80, 90, 60], maximize=False)
    assert res.status == "optimal"
    assert res.f == pytest.approx(240)
    assert np.allclose(res.x, [90, 0, 0, 60])


def test_eoq_example_by_hand():
    """2 склада: K·D = (1.5e7, 7.5e6), h = 90, p = 1500, B = 500 000.
    Вручную: Уилсон (577.35; 408.25) нарушает лимит; λ = 0.07114, Q = (390.5; 276.1)."""
    D = np.array([3000.0, 1500.0])
    K = np.array([5000.0, 5000.0])
    s = eoq_lagrange(D, K, 90.0, 1500.0, 500000.0)
    assert np.allclose(s["Q_wilson"], [577.35, 408.25], atol=0.01)
    assert s["active"] and s["lam"] == pytest.approx(0.07114, abs=1e-4)
    assert np.allclose(s["Q"], [390.5, 276.1], atol=0.1)
    assert 1500 * s["Q"].sum() / 2 == pytest.approx(500000, rel=1e-9)   # ограничение (10) активно
    # при большом лимите ограничение неактивно: λ = 0 и партии Уилсона
    s2 = eoq_lagrange(D, K, 90.0, 1500.0, 1e7)
    assert s2["lam"] == 0 and np.allclose(s2["Q"], s2["Q_wilson"])


def test_eoq_matches_kkt_numerically():
    """Решение Лагранжа не хуже любой допустимой точки (случайный поиск по границе)."""
    rng = np.random.default_rng(0)
    D, K, h, p, B = np.array([4000., 2500., 6000.]), np.array([5200., 6100., 4800.]), 90., 1500., 700000.
    s = eoq_lagrange(D, K, h, p, B)
    f = (lambda Q: np.sum(K * D / Q + h * Q / 2))
    best = f(s["Q"])
    for _ in range(2000):
        w = rng.dirichlet(np.ones(3))
        Q = w * 2 * B / p            # точки на границе p ΣQ/2 = B
        assert f(Q) >= best - 1e-6


def test_split_small_by_hand():
    """Депо и 3 ПВЗ на прямой: 0 —1— A —1— B —1— C; q = (4, 5, 6), Q = 10.
    Перестановка (A, B, C): рейсы {A, B} (длина 4) и {C} (длина 6); F = 100, c = 1 -> 210."""
    pts = np.array([[0, 0], [1, 0], [2, 0], [3, 0]], float)
    D = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))
    cost, routes, km = vrp.split([0, 1, 2], D, np.array([4, 5, 6]), 10, 1.0, 100.0)
    assert cost == pytest.approx(210) and routes == [[0, 1], [2]] and km == pytest.approx(10)


def test_cvrp_exact_vs_brute_force():
    """split + перебор перестановок = оптимум CVRP (сверка с перебором всех разбиений на рейсы)."""
    rng = np.random.default_rng(1)
    for _ in range(5):
        pts = rng.random((7, 2)) * 10
        D = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))
        q = rng.integers(2, 7, 6).astype(float)
        Q = 12.0
        ex, routes, _ = vrp.solve(D, q, Q, 1.0, 5.0, "exact")
        # независимый перебор: все перестановки и все способы разрезать их на рейсы
        best = np.inf
        for perm in permutations(range(6)):
            for mask in range(1 << 5):
                cuts = [i + 1 for i in range(5) if mask >> i & 1]
                parts = np.split(np.array(perm), cuts)
                if any(q[r].sum() > Q for r in parts):
                    continue
                c = sum(5.0 + vrp.route_length(r, D) for r in parts)
                best = min(best, c)
        assert ex.f == pytest.approx(best)


@pytest.mark.parametrize("method", ["sa", "aco", "ga", "tabu"])
def test_cvrp_metaheuristics_reach_optimum(method):
    rng = np.random.default_rng(2)
    pts = rng.random((8, 2)) * 10
    D = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))
    q = rng.integers(2, 7, 7).astype(float)
    ex, _, _ = vrp.solve(D, q, 12.0, 1.0, 5.0, "exact")
    res, routes, _ = vrp.solve(D, q, 12.0, 1.0, 5.0, method, budget=4000, seed=0)
    assert res.f >= ex.f - 1e-9
    assert res.f == pytest.approx(ex.f, rel=0.02)
    assert sorted(i for r in routes for i in r) == list(range(7))       # (13)
    assert all(q[r].sum() <= 12.0 for r in routes)                      # (14)


def test_recourse():
    D = np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]], float)
    samples = np.array([[3, 3], [6, 5]], float)       # сценарий 2: перегруз во 2-м пункте
    extra, pfail, ex = vrp.recourse([[0, 1]], D, 10, samples, c_km=1.0, penalty=7)
    assert ex.tolist() == [0.0, 2 * 2 + 7] and pfail == 0.5


# ------------------------------------------------ полный расчёт: допустимость


def test_pipeline_feasible(data):
    d = copy.deepcopy(data)
    d["random"]["samples"] = 300
    d["methods"]["stage1"]["budget"] = 1500
    d["methods"]["stage4"]["budget"] = 1500
    R = solve_all(d, quick=True)
    assert R["ok"] and all(R["checks"].values()), R["checks"]
    m, s2, s3, s4 = R["model"], R["stage2"], R["stage3"], R["stage4"]
    assert np.all(s2["X"].sum(axis=1) <= m.a + 1e-7)                  # (6)
    assert np.allclose(s2["X"].sum(axis=0), s2["b"])                    # (7)
    assert s2["linprog"] == pytest.approx(s2["cost"])                   # независимый метод
    assert s3["capital_used"] <= s3["B"] * (1 + 1e-9)                   # (10)
    # E[затраты] выбранного по мат. ожиданию плана не больше, чем у планов по среднему и максимуму
    c = {str(x["alpha"]): x["expected"] for x in s4["candidates"]}
    assert s4["chosen"]["expected"] <= min(c["0.0"], c["max"]) + 1e-9
    # план по максимальному спросу никогда не требует возвратов
    assert next(x for x in s4["candidates"] if x["alpha"] == "max")["p_any"] == 0
    for r in R["stage5"]:
        a, b = d["schedule"]["window"]
        assert a <= r["piyavsky"].x <= b                                 # (17)
        grid = np.linspace(a, b, 5001)
        assert r["piyavsky"].f <= min(r["f"](t) for t in grid) + d["methods"]["stage5"]["eps"] + 1e-9


def test_reproducible_with_seed(data):
    d = copy.deepcopy(data)
    d["random"]["samples"] = 200
    d["methods"]["stage1"]["budget"] = 600
    d["methods"]["stage4"]["budget"] = 600
    r1, r2 = solve_all(d, quick=True), solve_all(d, quick=True)
    assert r1["total"] == r2["total"]


# ------------------------------------------------ валидация входных данных


@pytest.mark.parametrize("patch,needle", [
    (lambda d: d["fleet"].update(capacity=30), "больше вместимости машины"),
    (lambda d: d["sources"][0].update(supply=10), "транспортная задача несовместна"),
    (lambda d: d["customers"][3].update(demand_min=99), "demand_min <= demand_mean <= demand_max"),
    (lambda d: d["customers"][0].update(x=-5), "customers[0].x: должно быть >= 0"),
    (lambda d: d["random"].update(principle="optimism"), "random.principle"),
    (lambda d: d["methods"]["stage1"].update(method="magic"), "methods.stage1.method"),
    (lambda d: d["schedule"].update(window=[20, 7]), "schedule.window"),
    (lambda d: d["fleet"].pop("speed_kmh"), "fleet.speed_kmh: обязательное поле отсутствует"),
    (lambda d: d["replenishment"].update(capital_limit="много"), "ожидается число"),
])
def test_validation_messages(data, patch, needle):
    d = copy.deepcopy(data)
    patch(d)
    with pytest.raises(InputError) as exc:
        validate(d)
    assert any(needle in e for e in exc.value.errors), exc.value.errors


def test_bad_json(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text('{"city": {', encoding="utf-8")
    with pytest.raises(InputError) as exc:
        load(p)
    assert "некорректный JSON" in exc.value.errors[0]


def test_model_formulas(data):
    m = Model(data)
    assert m.dist([[0, 0]], [[3, 4]])[0, 0] == pytest.approx(5 * data["city"]["road_factor"])
    assert m.zone_violation([[10, 10.5]]) == pytest.approx(2.6 ** 2)
    assert np.all(m.demand("guaranteed") == m.qmax) and np.all(m.demand("mean") == m.mu)
    S = m.sample_demand(5000, np.random.default_rng(0))
    assert np.all(S >= m.qmin - 1e-9) and np.all(S <= m.qmax + 1e-9)
    assert np.allclose(S.mean(axis=0), (m.qmin + m.mu + m.qmax) / 3, rtol=0.03)   # среднее треугольного
    json.dumps(data)


# ------------------------------------------------ единый интерфейс методов


def test_unified_solver_interface():
    from optilab.core import Problem
    from optilab.solver import (ContinuousTask, LPTask, ScalarTask, SeparableTask, methods_for, solve)
    sphere = Problem(f=lambda x: float(np.sum((x - 1) ** 2)), bounds=[[-5, 5], [-5, 5]])
    for key in methods_for(ContinuousTask):
        sol = solve(key, ContinuousTask(sphere, 2000), seed=0)
        assert sol.f < 1e-2 and sol.iterations > 0 and sol.evaluations <= 2000 and sol.time >= 0
    lp = solve("simplex", LPTask([2, 4, 3, 1], [[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0], [0, 1, 0, 1]],
                                 ["<=", "<=", "=", "="], [100, 80, 90, 60]))
    assert lp.f == pytest.approx(240) and lp.status == "optimal"
    eoq = solve("lagrange", SeparableTask(np.array([3000.0, 1500.0]), np.array([5000.0, 5000.0]), 90.0, 1500.0, 5e5))
    assert np.allclose(eoq.x, [390.5, 276.1], atol=0.1)
    one = solve("piyavsky", ScalarTask(lambda t: (t - 2) ** 2, 0, 5, eps=1e-6))
    assert abs(one.x - 2) < 1e-2
    with pytest.raises(ValueError):          # метод не подходит к типу задачи
        solve("simplex", ScalarTask(lambda t: t, 0, 1))
