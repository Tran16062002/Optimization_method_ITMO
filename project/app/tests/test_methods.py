"""Проверка непрерывных методов, метода ломаных и разбора формул."""
import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from optilab import expr as E
from optilab.core import Problem
from optilab.functions import CATALOG, get_problem
from optilab.methods import METHODS, run
from optilab.methods.operators import (CROSSOVER, MUTATION, PERM_CROSSOVER, PERM_MUTATION,
                                       SELECTION)
from optilab.methods.piyavsky import golden_section, piyavsky

ALL = list(METHODS)


@pytest.mark.parametrize("key", ALL)
def test_sphere_converges(key):
    p = get_problem("sphere", 2, shift=True)
    r = run(key, p, max_evals=3000, seed=0)
    assert r.f < 1e-3, (key, r.f)
    assert np.linalg.norm(r.x - p.x_opt) < 0.05


@pytest.mark.parametrize("key", ALL)
def test_budget_bounds_and_reproducibility(key):
    p = get_problem("rastrigin", 3, shift=True)
    r1 = run(key, p, max_evals=777, seed=5)
    r2 = run(key, p, max_evals=777, seed=5)
    assert r1.nfev <= 777
    assert r1.f == r2.f
    assert np.all(r1.x >= p.lo - 1e-12) and np.all(r1.x <= p.hi + 1e-12)
    assert np.isclose(p.f(r1.x), r1.f)
    # история монотонна и согласована с итогом
    h = np.asarray(r1.history_f)
    assert np.all(np.diff(h) <= 1e-12) and np.isclose(h[-1], r1.f)


@pytest.mark.parametrize("key", ["nelder_mead", "direct", "de", "pso", "ants", "bees", "evolution"])
def test_multimodal_2d(key):
    """На функции Растригина 2D хорошие глобальные методы находят минимум в большинстве запусков."""
    p = get_problem("rastrigin", 2, shift=True)
    hits = sum(run(key, p, max_evals=4000, seed=s).f < 1e-3 for s in range(5))
    assert hits >= 3, (key, hits)


def test_gradient_matches_analytic():
    from optilab.methods.gradient import numeric_grad
    for k, (_, f, g, _, _, _, only2d) in CATALOG.items():
        if g is None:
            continue
        x = np.random.default_rng(1).uniform(-1, 1, 2 if only2d else 4)
        assert np.allclose(numeric_grad(f, x, np.full(x.size, 1e-6)), g(x), rtol=1e-4, atol=1e-4), k


def test_nelder_mead_rosenbrock():
    p = get_problem("rosenbrock", 2)
    r = run("nelder_mead", p, max_evals=3000, seed=0)
    assert r.f < 1e-10
    assert sum(r.extra["operations"].values()) > 0


def test_direct_rectangles_cover_box():
    p = get_problem("himmelblau", 2)
    r = run("direct", p, max_evals=500)
    R = r.extra["rectangles"]
    assert np.isclose(np.sum(R[:, 2] * R[:, 3]), 1.0)  # прямоугольники разбивают куб


# ----------------------------------------------------------------- метод ломаных

ONE_D = [
    ("x + sin(3.14159*x)", -5, 5),
    ("10 + x^2 - 10*cos(2*pi*x)", -4, 4.5),
    ("-20*exp(-0.2*abs(x)) - exp(cos(2*pi*x)) + 20 + e", -4, 3),
    ("sin(x) + sin(10*x/3)", 2.7, 7.5),
]


def _true_min(f, a, b):
    xs = np.linspace(a, b, 200001)  # эталон только для проверки
    v = np.array([f(x) for x in xs])
    i = int(np.argmin(v))
    lo, hi = xs[max(i - 1, 0)], xs[min(i + 1, len(xs) - 1)]
    r = minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 1e-12})
    return min(r.fun, v[i])


@pytest.mark.parametrize("s,a,b", ONE_D)
def test_piyavsky_adaptive(s, a, b):
    e = E.parse(s)
    f = (lambda x: float(e(x)))
    res = piyavsky(f, a, b, eps=0.01)
    fstar = _true_min(f, a, b)
    assert res.f - fstar <= 0.01 + 1e-9
    assert res.lower_bound <= res.f
    assert res.nfev == len(res.order) and res.nfev < 2000


def test_piyavsky_fixed_L_guarantee():
    f = (lambda x: x + np.sin(3.14159 * x))
    L = 1 + 3.14159   # точная константа Липшица
    res = piyavsky(f, -5, 5, eps=1e-3, L=L)
    fstar = _true_min(f, -5, 5)
    assert res.lower_bound <= fstar + 1e-12 <= res.f + 1e-12
    assert res.f - fstar <= 1e-3


def test_piyavsky_maximize_and_vertices():
    f = (lambda x: -(x - 1) ** 2)
    res = piyavsky(f, -2, 3, eps=1e-4, L=10, maximize=True)
    assert abs(res.x - 1) < 1e-2 and abs(res.f) < 1e-4
    xv, pv = res.vertices()
    assert np.all((xv >= res.points[:-1] - 1e-12) & (xv <= res.points[1:] + 1e-12))


def test_golden_section():
    x, fx, it, _ = golden_section(lambda x: (x - 2) ** 2, 0, 5, eps=1e-8)
    assert abs(x - 2) < 1e-7


# ----------------------------------------------------------------- разбор формул


def test_expr_parse():
    e = E.parse("f(x) = x^2 + sin(pi*x)")
    assert e.variables == ["x"] and np.isclose(e(0.5), 1.25)
    g = E.parse_equation("x^2 + y^2 = 5")
    assert g.variables == ["x", "y"] and np.isclose(g(1, 2), 0)
    assert E.variables_of("f(x, y, z, w) = 2*w + x", "w^2 + x^2 = 1") == ["x", "y", "z", "w"]


@pytest.mark.parametrize("bad", ["__import__('os').system('ls')", "x.__class__", "open('a')",
                                 "(lambda: 1)()", "x if x else 1", "'abc'", "[x for x in y]"])
def test_expr_rejects_code(bad):
    with pytest.raises(E.ExprError):
        E.parse(bad)


# ----------------------------------------------------------------- операторы


def test_operators():
    rng = np.random.default_rng(0)
    p1, p2 = rng.permutation(12), rng.permutation(12)
    for name, cx in PERM_CROSSOVER.items():
        for _ in range(50):
            c = cx(p1, p2, rng)
            assert sorted(c) == list(range(12)), name
    for name, m in PERM_MUTATION.items():
        assert sorted(m(p1, rng)) == list(range(12)), name
    a, b = np.zeros(3), np.ones(3)
    for name, cx in CROSSOVER.items():
        c1, c2 = cx(a, b, rng)
        assert c1.shape == (3,) and np.all(np.isfinite(c1)), name
    lo, hi = -np.ones(3), np.ones(3)
    for name, m in MUTATION.items():
        assert m(np.zeros(3), rng, lo, hi, 1.0).shape == (3,), name
    fit = np.array([3.0, 1.0, 2.0, 5.0])
    for name, sel in SELECTION.items():
        idx = sel(fit, 4000, rng)
        counts = np.bincount(idx, minlength=4)
        assert counts[1] > counts[3], name  # лучшая выбирается чаще худшей
