"""Графики задачи доставки."""
from __future__ import annotations

import numpy as np
from matplotlib.patches import Circle

from ..plots import AXIS, BLUES, INK, INK2, MUTED, SERIES, plt
from . import vrp


def _hh(t):
    return f"{int(t):02d}:{int(round(60 * (t % 1))) % 60:02d}"


def city_map(m, s1=None, s2=None, s4=None, title="Сеть доставки: ПВЗ, склады, источники, рейсы"):
    fig, ax = plt.subplots(figsize=(8.2, 7.4))
    L = m.data["city"]["size_km"]
    xs = np.linspace(0, L, 160)
    A, B = np.meshgrid(xs, xs)
    rent = m.rent(np.dstack([A, B]).reshape(-1, 2)).reshape(A.shape)
    im = ax.contourf(A, B, rent, levels=12, cmap=BLUES, alpha=0.35)
    fig.colorbar(im, ax=ax, shrink=0.65, label="аренда склада, ₽/день")
    ax.plot([0, L, L, 0, 0], [0, 0, L, L, 0], color=AXIS, lw=1)
    for z in m.data["warehouses"].get("forbidden_zones", []):
        ax.add_patch(Circle((z["x"], z["y"]), z["r"], fc="#e1e0d9", ec=INK2, lw=1, hatch="//", alpha=0.9))
        ax.annotate(z["name"], (z["x"], z["y"]), ha="center", va="center", fontsize=8, color=INK)
    lab = s1["labels"] if s1 else np.zeros(len(m.mu), int)
    cols = [SERIES[j % 8] for j in range(m.K)]
    ax.scatter(m.C[:, 0], m.C[:, 1], s=12 + 2.2 * m.mu, c=[cols[k] for k in lab] if s1 else INK2,
               edgecolor="white", lw=1, zorder=4)
    if s4:
        for p in s4["chosen"]["plan"]:
            pts = np.vstack([s1["P"][p["warehouse"]], m.C[p["idx"]]])
            for r in p["routes"]:
                path = np.r_[0, np.asarray(r) + 1, 0]
                ax.plot(pts[path, 0], pts[path, 1], color=cols[p["warehouse"]], lw=1.5, zorder=3)
    for s, src in zip(m.S, m.data["sources"]):
        ax.scatter([s[0]], [s[1]], marker="^", s=240, color=SERIES[3], edgecolor=INK, lw=1.2, zorder=6)
        ax.annotate(src["name"], s, xytext=(0, 12), textcoords="offset points", ha="center", fontsize=9,
                    fontweight="bold")
    if s1 is not None:
        P = s1["P"]
        if s2 is not None and s2.get("ok"):
            X = s2["X"]
            for si, s in enumerate(m.S):
                for j in range(m.K):
                    if X[si, j] > 1e-6:
                        ax.annotate("", xy=P[j], xytext=s, arrowprops=dict(arrowstyle="-|>", color=MUTED,
                                    lw=0.6 + 4 * X[si, j] / X.max(), alpha=0.7, shrinkA=8, shrinkB=10), zorder=2)
                        mid = 0.55 * s + 0.45 * P[j]
                        ax.annotate(f"{X[si, j]:.0f}", mid, fontsize=8, color=INK2,
                                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
        for j, p in enumerate(P):
            ax.scatter([p[0]], [p[1]], marker="s", s=230, color=cols[j], edgecolor=INK, lw=1.5, zorder=7)
            ax.annotate(f"Склад {j + 1}", p, xytext=(9, -14), textcoords="offset points", fontsize=9,
                        fontweight="bold", zorder=8)
    lo = min(-1, m.S[:, 0].min() - 2, m.S[:, 1].min() - 2)
    hi = max(L + 1, m.S[:, 0].max() + 2, m.S[:, 1].max() + 2)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("км")
    ax.set_ylabel("км")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def stage1_methods(s1):
    rows = sorted(s1["rows"].values(), key=lambda r: (r["median"], r["best"]))
    fig, ax = plt.subplots(figsize=(8, 0.38 * len(rows) + 1.5))
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows):
        ax.hlines(yi, r["best"], r["worst"], color=AXIS, lw=3)
    ax.scatter([r["best"] for r in rows], y, color=SERIES[0], s=36, zorder=3, label="лучший запуск")
    ax.scatter([r["median"] for r in rows], y, color=SERIES[1], s=36, zorder=3, label="медиана")
    ax.set_yticks(y, [r["method"] for r in rows])
    ax.set_xlabel("F1, ₽ в день")
    ax.set_title("Этап 1: размещение складов — сравнение методов при одинаковом бюджете")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    return fig


def convergence_stage1(s1, keys=("de", "pso", "nelder_mead", "gradient")):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for i, k in enumerate([k for k in keys if k in s1["rows"]][:8]):
        r = s1["rows"][k]["result"]
        ax.plot(r.history_nfev, r.history_f, color=SERIES[i], lw=2, label=s1["rows"][k]["method"])
    ax.set_xscale("log")
    ax.set_xlabel("вычислений F1")
    ax.set_ylabel("лучшее F1, ₽/день")
    lo = min(s1["rows"][k]["best"] for k in s1["rows"])
    ax.set_ylim(lo * 0.995, lo * 1.25)
    ax.set_title("Этап 1: сходимость (лучший запуск)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def eoq_chart(s3):
    K = len(s3["Q"])
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 3.8), width_ratios=[1, 1.3])
    x = np.arange(K)
    ax.bar(x - 0.2, s3["Q_wilson"], 0.38, color=SERIES[0], label="Уилсон (без лимита)")
    ax.bar(x + 0.2, s3["Q"], 0.38, color=SERIES[1], label="с лимитом капитала (Лагранж)")
    for i in range(K):
        ax.annotate(f"{s3['Q_wilson'][i]:.0f}", (x[i] - 0.2, s3["Q_wilson"][i]), ha="center", va="bottom", fontsize=8)
        ax.annotate(f"{s3['Q'][i]:.0f}", (x[i] + 0.2, s3["Q"][i]), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, [f"Склад {j + 1}" for j in range(K)])
    ax.set_ylabel("партия, посылок")
    ax.set_title("Этап 3: размер партии пополнения")
    ax.legend(fontsize=8)
    D, Kc, h, p, B = s3["D"], s3["K"], s3["h"], s3["p"], s3["B"]
    lam_hi = max(4 * s3["lam"], 1e-6)
    ls = np.linspace(0, lam_hi, 300)
    Qf = (lambda l: np.sqrt(2 * Kc * D / (h + l * p)))
    phi = [np.sum(Kc * D / Qf(l) + h * Qf(l) / 2) + l * (p * Qf(l).sum() / 2 - B) for l in ls]
    ax2.plot(ls, phi, color=INK2, lw=1.8, label="φ(λ) — двойственная функция")
    if s3.get("piyavsky") is not None:
        pv = s3["piyavsky"]
        ax2.scatter(pv.order, [np.interp(v, ls, phi) for v in pv.order], s=6, color=SERIES[0], alpha=0.5,
                    label=f"испытания метода ломаных ({pv.nfev})", zorder=3)
    ax2.axvline(s3["lam"], color=SERIES[1], ls="--", lw=1.2, label=f"λ* = {s3['lam']:.4f} (Ньютон)")
    ax2.set_xlabel("λ, ₽ затрат на 1 ₽ капитала")
    ax2.set_ylabel("₽ за горизонт")
    ax2.set_title("max φ(λ) = min прямой задачи")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    return fig


def principles_chart(s4):
    c = s4["candidates"]
    names = ["q_max" if x["alpha"] == "max" else ("μ" if x["alpha"] == 0 else f"+{100 * x['alpha']:.0f}%") for x in c]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(c))
    ax.plot(x, [v["plan_cost"] for v in c], color=SERIES[0], marker="o", lw=2, label="затраты плана (без сбоев)")
    ax.plot(x, [v["expected"] for v in c], color=SERIES[1], marker="o", lw=2, label="E[затраты] с возвратами")
    ax.plot(x, [v["worst"] for v in c], color=SERIES[6], marker="o", lw=2, label="худший сценарий")
    best = int(np.argmin([v["expected"] for v in c]))
    ax.scatter([best], [c[best]["expected"]], s=160, facecolor="none", edgecolor=SERIES[7], lw=2, zorder=5)
    ax.set_xticks(x, names)
    ax.set_xlabel("спрос, по которому строится план")
    ax.set_ylabel("₽ в день")
    ax.set_title("Этап 4: принцип учёта случайного спроса")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def routes_detail(m, s1, s4):
    plan = s4["chosen"]["plan"]
    fig, axes = plt.subplots(1, len(plan), figsize=(4.6 * len(plan), 4.6), squeeze=False)
    for ax, p in zip(axes[0], plan):
        pts = np.vstack([s1["P"][p["warehouse"]], m.C[p["idx"]]])
        for k, r in enumerate(p["routes"]):
            path = np.r_[0, np.asarray(r) + 1, 0]
            ax.plot(pts[path, 0], pts[path, 1], color=SERIES[k % 8], lw=1.8,
                    label=f"рейс {k + 1}: {s4['q'][p['idx'][r]].sum():.0f} пос., {vrp.route_length(r, p['D']):.1f} км")
        ax.scatter(pts[1:, 0], pts[1:, 1], s=30, color=INK2, edgecolor="white", zorder=3)
        for i, (x, y) in enumerate(pts[1:]):
            ax.annotate(m.ids[p["idx"][i]], (x, y), xytext=(3, 3), textcoords="offset points", fontsize=7)
        ax.scatter([pts[0, 0]], [pts[0, 1]], marker="s", s=150, color=SERIES[3], edgecolor=INK, zorder=4)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(f"Склад {p['warehouse'] + 1}: {p['cost']:.0f} ₽", fontsize=10)
        ax.legend(fontsize=7, loc="best")
    fig.suptitle("Этап 4: рейсы (загрузка по плановому спросу)", fontweight="bold")
    fig.tight_layout()
    return fig


def vrp_convergence(m, s1, s4, budget, seed):
    """Сходимость методов на маршрутах самого большого склада."""
    from ..methods.perm import PERM_METHODS
    p = max(s4["chosen"]["plan"], key=lambda p: len(p["idx"]))
    f = m.data["fleet"]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for i, key in enumerate(PERM_METHODS):
        res, _, _ = vrp.solve(p["D"], s4["q"][p["idx"]], f["capacity"], f["cost_per_km"],
                              f["fixed_cost_per_route"], key, budget, seed)
        ax.plot(res.history_nfev, res.history, color=SERIES[i], lw=2, label=PERM_METHODS[key][0])
    ax.set_xscale("log")
    ax.set_xlabel("вычислений стоимости (split)")
    ax.set_ylabel("₽ в день")
    ax.set_title(f"Этап 4: сходимость методов, склад {p['warehouse'] + 1} ({len(p['idx'])} ПВЗ)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def departure(m, r):
    from ..plots import plot_piyavsky
    a, b = m.data["schedule"]["window"]
    fig = plot_piyavsky(r["piyavsky"], r["f"], a, b, xlabel="время выезда, ч",
                        title=f"Этап 5: затраты рейса {r['route'] + 1} склада {r['warehouse'] + 1} "
                              f"от времени выезда (лучший: {_hh(r['piyavsky'].x)}, золотое сечение: {_hh(r['golden'][0])})")
    return fig


def cost_breakdown(total):
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    names = list(total)[::-1]
    vals = [total[k] for k in names]
    ax.barh(names, vals, color=SERIES[0], height=0.6)
    for i, v in enumerate(vals):
        ax.annotate(f"{v:,.0f} ₽".replace(",", " "), (v, i), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8)
    ax.set_xlabel("₽ в день")
    ax.set_title(f"Структура затрат: всего {sum(vals):,.0f} ₽/день".replace(",", " "))
    ax.set_xlim(0, max(vals) * 1.2)
    fig.tight_layout()
    return fig


def sensitivity_chart(rows, param, xlabel, keys, title):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    xs = [r[param] for r in rows]
    for i, (k, name) in enumerate(keys):
        ax.plot(xs, [r[k] for r in rows], marker="o", lw=2, color=SERIES[i], label=name)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("₽ в день")
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig
