"""Тестовые функции (минимизация). Все функции принимают вектор x любой размерности
(кроме двумерных Химмельблау и Бута)."""
from __future__ import annotations

import numpy as np

from .core import Problem


def sphere(x):
    return float(np.sum(x ** 2))


def rosenbrock(x):
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))


def rastrigin(x):
    return float(10 * x.size + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x)))


def ackley(x):
    d = x.size
    return float(-20 * np.exp(-0.2 * np.sqrt(np.sum(x ** 2) / d))
                 - np.exp(np.sum(np.cos(2 * np.pi * x)) / d) + 20 + np.e)


def griewank(x):
    i = np.arange(1, x.size + 1)
    return float(1 + np.sum(x ** 2) / 4000 - np.prod(np.cos(x / np.sqrt(i))))


def schwefel(x):
    return float(418.9828872724338 * x.size - np.sum(x * np.sin(np.sqrt(np.abs(x)))))


def levy(x):
    w = 1 + (x - 1) / 4
    return float(np.sin(np.pi * w[0]) ** 2
                 + np.sum((w[:-1] - 1) ** 2 * (1 + 10 * np.sin(np.pi * w[:-1] + 1) ** 2))
                 + (w[-1] - 1) ** 2 * (1 + np.sin(2 * np.pi * w[-1]) ** 2))


def styblinski_tang(x):
    return float(0.5 * np.sum(x ** 4 - 16 * x ** 2 + 5 * x))


def himmelblau(x):
    return float((x[0] ** 2 + x[1] - 11) ** 2 + (x[0] + x[1] ** 2 - 7) ** 2)


def booth(x):
    return float((x[0] + 2 * x[1] - 7) ** 2 + (2 * x[0] + x[1] - 5) ** 2)


# Аналитические градиенты для гладких функций (для градиентного метода; для остальных
# используется центральная разностная производная).
def _grad_sphere(x):
    return 2 * x


def _grad_rosenbrock(x):
    g = np.zeros_like(x)
    g[:-1] = -400 * x[:-1] * (x[1:] - x[:-1] ** 2) - 2 * (1 - x[:-1])
    g[1:] += 200 * (x[1:] - x[:-1] ** 2)
    return g


def _grad_rastrigin(x):
    return 2 * x + 20 * np.pi * np.sin(2 * np.pi * x)


def _grad_himmelblau(x):
    a = x[0] ** 2 + x[1] - 11
    b = x[0] + x[1] ** 2 - 7
    return np.array([4 * x[0] * a + 2 * b, 2 * a + 4 * x[1] * b])


def _grad_booth(x):
    a = x[0] + 2 * x[1] - 7
    b = 2 * x[0] + x[1] - 5
    return np.array([2 * a + 4 * b, 4 * a + 2 * b])


def _grad_styblinski(x):
    return 0.5 * (4 * x ** 3 - 32 * x + 5)


# key: (название, функция, градиент, границы по каждой оси, x*(d), f*, только 2D?)
CATALOG = {
    "sphere": ("Сфера", sphere, _grad_sphere, (-5.12, 5.12), lambda d: np.zeros(d), 0.0, False),
    "rosenbrock": ("Розенброк", rosenbrock, _grad_rosenbrock, (-2.048, 2.048),
                   lambda d: np.ones(d), 0.0, False),
    "rastrigin": ("Растригин", rastrigin, _grad_rastrigin, (-5.12, 5.12),
                  lambda d: np.zeros(d), 0.0, False),
    "ackley": ("Экли", ackley, None, (-32.768, 32.768), lambda d: np.zeros(d), 0.0, False),
    "griewank": ("Гриванк", griewank, None, (-600.0, 600.0), lambda d: np.zeros(d), 0.0, False),
    "schwefel": ("Швефель", schwefel, None, (-500.0, 500.0),
                 lambda d: np.full(d, 420.9687462275036), 0.0, False),
    "levy": ("Леви", levy, None, (-10.0, 10.0), lambda d: np.ones(d), 0.0, False),
    "styblinski_tang": ("Стыблински–Танг", styblinski_tang, _grad_styblinski, (-5.0, 5.0),
                        lambda d: np.full(d, -2.903534027771178), None, False),
    "himmelblau": ("Химмельблау", himmelblau, _grad_himmelblau, (-5.0, 5.0),
                   lambda d: np.array([3.0, 2.0]), 0.0, True),
    "booth": ("Бут", booth, _grad_booth, (-10.0, 10.0), lambda d: np.array([1.0, 3.0]), 0.0, True),
}


def get_problem(key: str, dim: int = 2, shift: bool = False) -> Problem:
    """shift=True — функция смещается: f(x - s) с фиксированным s (до 20% ширины).
    Иначе у многих тестовых функций минимум в центре области, и метод DIRECT,
    который первым вычисляет f в центре, находит его «бесплатно»."""
    title, f, g, (lo, hi), xopt, fopt, only2d = CATALOG[key]
    if only2d:
        dim = 2
    if key == "styblinski_tang":
        fopt = -39.16616570377142 * dim
    x_opt = xopt(dim)
    name = f"{title} ({dim}D)"
    # Швефель не смещается: вне [-500, 500] функция не ограничена снизу, и минимум
    # смещённой функции на прежнем прямоугольнике был бы другим.
    if shift and key != "schwefel":
        s = np.random.default_rng(12345 + dim).uniform(-0.2, 0.2, dim) * (hi - lo)
        s = np.clip(x_opt + s, lo + 0.05 * (hi - lo), hi - 0.05 * (hi - lo)) - x_opt
        f0, g0 = f, g
        f = (lambda x, f0=f0, s=s: f0(x - s))
        g = (lambda x, g0=g0, s=s: g0(x - s)) if g0 is not None else None
        x_opt = x_opt + s
        name += ", смещённая"
    return Problem(f=f, bounds=np.tile([lo, hi], (dim, 1)), name=name,
                   x_opt=x_opt, f_opt=fopt, grad=g)


def function_names() -> dict[str, str]:
    return {k: v[0] for k, v in CATALOG.items()}
