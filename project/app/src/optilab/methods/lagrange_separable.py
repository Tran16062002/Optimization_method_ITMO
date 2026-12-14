"""Метод множителей Лагранжа для сепарабельной выпуклой задачи с одним ограничением
(модель Уилсона с лимитом капитала, этап 3 задачи доставки):

    min  sum_j K_j D_j / Q_j + h Q_j / 2     при   p * sum_j Q_j / 2 <= B,  Q_j > 0.

Условия Куна–Таккера дают Q_j(lam) в явном виде, остаётся найти один скаляр lam.
"""
from __future__ import annotations

import numpy as np


def eoq_lagrange(D, Kc, h, p, B, tol=1e-10):
    """min sum K_j D_j / Q_j + h Q_j / 2   при   p * sum Q_j / 2 <= B.

    Функция Лагранжа L = sum(K D / Q + h Q / 2) + lam (p sum Q / 2 - B).
    dL/dQ_j = -K_j D_j / Q_j^2 + (h + lam p) / 2 = 0  =>  Q_j(lam) = sqrt(2 K_j D_j / (h + lam p)).
    Если партии Уилсона Q_j(0) укладываются в лимит — ограничение неактивно, lam = 0.
    Иначе lam > 0 — корень g(lam) = p sum Q_j(lam) / 2 - B = 0 (g убывает), метод Ньютона
    с защитой делением отрезка пополам. Возвращает словарь с шагами."""
    Qf = (lambda lam: np.sqrt(2 * Kc * D / (h + lam * p)))
    g = (lambda lam: p * Qf(lam).sum() / 2 - B)
    dg = (lambda lam: -p * p / 4 * np.sum(Qf(lam) / (h + lam * p)))
    steps = []
    Q0 = Qf(0.0)
    if g(0.0) <= 0:
        return {"lam": 0.0, "Q": Q0, "Q_wilson": Q0, "active": False, "steps": steps}
    lo, hi = 0.0, 1e-6
    while g(hi) > 0:
        lo, hi = hi, hi * 2
    lam = 0.5 * (lo + hi)
    for k in range(100):
        gv = g(lam)
        steps.append((k, lam, gv))
        if abs(gv) < tol * B:
            break
        if gv > 0:
            lo = lam
        else:
            hi = lam
        new = lam - gv / dg(lam)
        lam = new if lo < new < hi else 0.5 * (lo + hi)
    return {"lam": float(lam), "Q": Qf(lam), "Q_wilson": Q0, "active": True, "steps": steps}


def eoq_cost(Q, D, Kc, h):
    return float(np.sum(Kc * D / Q + h * Q / 2))
