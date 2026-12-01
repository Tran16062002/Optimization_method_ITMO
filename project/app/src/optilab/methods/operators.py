"""Генетические операторы: отбор, кроссовер, мутация.

Вещественное кодирование (точка x из R^n) и перестановочное (маршрут коммивояжёра).
Операторы вынесены отдельно, чтобы их можно было комбинировать в ГА и сравнивать.
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------- отбор (минимизация)


def tournament(fit: np.ndarray, n: int, rng, k: int = 3) -> np.ndarray:
    """Турнир: из k случайных особей побеждает лучшая."""
    cand = rng.integers(0, fit.size, size=(n, k))
    return cand[np.arange(n), np.argmin(fit[cand], axis=1)]


def roulette(fit: np.ndarray, n: int, rng) -> np.ndarray:
    """Рулетка: вероятность пропорциональна (f_max - f_i) + малое число."""
    w = fit.max() - fit
    w = w + 1e-9 * (w.max() + 1.0)  # чтобы и худшая особь имела шанс, а сумма была > 0
    return rng.choice(fit.size, size=n, p=w / w.sum())


def rank(fit: np.ndarray, n: int, rng, s: float = 1.7) -> np.ndarray:
    """Ранговый отбор (линейное ранжирование, давление s в [1, 2])."""
    N = fit.size
    order = np.argsort(np.argsort(-fit))  # худший -> 0, лучший -> N-1
    p = (2 - s) / N + 2 * order * (s - 1) / (N * (N - 1))
    return rng.choice(N, size=n, p=p / p.sum())


SELECTION = {"tournament": tournament, "roulette": roulette, "rank": rank}
SELECTION_NAMES = {"tournament": "Турнир", "roulette": "Рулетка", "rank": "Ранговый"}

# ------------------------------------------------------ кроссовер (вещественный)


def blx(p1, p2, rng, alpha=0.5, **_):
    """BLX-a: потомок равномерно в [min - a*I, max + a*I] по каждой координате."""
    lo, hi = np.minimum(p1, p2), np.maximum(p1, p2)
    d = hi - lo
    return (lo - alpha * d + rng.random(p1.size) * (1 + 2 * alpha) * d,
            lo - alpha * d + rng.random(p1.size) * (1 + 2 * alpha) * d)


def sbx(p1, p2, rng, eta=15.0, **_):
    """Имитация одноточечного двоичного кроссовера (SBX, Деб)."""
    u = rng.random(p1.size)
    beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta + 1)), (1 / (2 * (1 - u))) ** (1 / (eta + 1)))
    c1 = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
    c2 = 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)
    return c1, c2


def arithmetic(p1, p2, rng, **_):
    """Арифметический: c = l*p1 + (1-l)*p2, l ~ U(0, 1)."""
    lam = rng.random()
    return lam * p1 + (1 - lam) * p2, (1 - lam) * p1 + lam * p2


def uniform_x(p1, p2, rng, **_):
    """Равномерный: каждая координата берётся от случайного родителя."""
    m = rng.random(p1.size) < 0.5
    return np.where(m, p1, p2), np.where(m, p2, p1)


def one_point(p1, p2, rng, **_):
    """Одноточечный: обмен хвостами векторов."""
    if p1.size < 2:
        return arithmetic(p1, p2, rng)
    k = rng.integers(1, p1.size)
    return np.r_[p1[:k], p2[k:]], np.r_[p2[:k], p1[k:]]


CROSSOVER = {"blx": blx, "sbx": sbx, "arithmetic": arithmetic, "uniform": uniform_x,
             "one_point": one_point}
CROSSOVER_NAMES = {"blx": "BLX-α", "sbx": "SBX", "arithmetic": "Арифметический",
                   "uniform": "Равномерный", "one_point": "Одноточечный"}

# --------------------------------------------------------- мутация (вещественная)


def gauss_mut(x, rng, lo, hi, pm, sigma=0.1, **_):
    """Гауссова: x_i += N(0, (sigma * ширина_i)^2) с вероятностью pm."""
    m = rng.random(x.size) < pm
    return x + m * rng.normal(0, 1, x.size) * sigma * (hi - lo)


def uniform_mut(x, rng, lo, hi, pm, **_):
    """Случайная замена координаты на равномерную из [lo_i, hi_i]."""
    m = rng.random(x.size) < pm
    return np.where(m, lo + rng.random(x.size) * (hi - lo), x)


def poly_mut(x, rng, lo, hi, pm, eta_m=20.0, **_):
    """Полиномиальная мутация (Деб)."""
    m = rng.random(x.size) < pm
    u = rng.random(x.size)
    d = np.where(u < 0.5, (2 * u) ** (1 / (eta_m + 1)) - 1, 1 - (2 * (1 - u)) ** (1 / (eta_m + 1)))
    return x + m * d * (hi - lo)


MUTATION = {"gauss": gauss_mut, "uniform": uniform_mut, "poly": poly_mut}
MUTATION_NAMES = {"gauss": "Гауссова", "uniform": "Равномерная", "poly": "Полиномиальная"}

# ---------------------------------------------------------------- перестановки


def ox(p1, p2, rng):
    """Упорядоченный кроссовер (OX): отрезок от первого родителя, остальное — в порядке
    второго."""
    n = p1.size
    a, b = sorted(rng.choice(n, 2, replace=False))
    child = -np.ones(n, dtype=int)
    child[a:b + 1] = p1[a:b + 1]
    used = set(child[a:b + 1].tolist())
    rest = [g for g in np.r_[p2[b + 1:], p2[:b + 1]] if g not in used]
    pos = [(b + 1 + i) % n for i in range(n - (b - a + 1))]
    child[pos] = rest
    return child


def pmx(p1, p2, rng):
    """Частично отображающий кроссовер (PMX)."""
    n = p1.size
    a, b = sorted(rng.choice(n, 2, replace=False))
    child = p2.copy()
    child[a:b + 1] = p1[a:b + 1]
    mapping = {int(p1[i]): int(p2[i]) for i in range(a, b + 1)}
    seg = set(p1[a:b + 1].tolist())
    for i in list(range(a)) + list(range(b + 1, n)):
        g = int(p2[i])
        while g in seg:
            g = mapping[g]
        child[i] = g
    return child


def swap_mut(p, rng):
    q = p.copy()
    i, j = rng.choice(p.size, 2, replace=False)
    q[i], q[j] = q[j], q[i]
    return q


def inversion_mut(p, rng):
    """Инверсия отрезка (то же, что ход 2-opt)."""
    q = p.copy()
    i, j = sorted(rng.choice(p.size, 2, replace=False))
    q[i:j + 1] = q[i:j + 1][::-1]
    return q


def insertion_mut(p, rng):
    q = list(p)
    i, j = rng.choice(len(q), 2, replace=False)
    g = q.pop(i)
    q.insert(j, g)
    return np.array(q)


PERM_CROSSOVER = {"ox": ox, "pmx": pmx}
PERM_MUTATION = {"inversion": inversion_mut, "swap": swap_mut, "insertion": insertion_mut}
PERM_NAMES = {"ox": "OX", "pmx": "PMX", "inversion": "Инверсия", "swap": "Обмен",
              "insertion": "Вставка"}
