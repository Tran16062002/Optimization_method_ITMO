"""Графики (Matplotlib). Все функции возвращают Figure — их используют и веб-интерфейс,
и консольный режим (сохранение в out/)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Circle, Polygon, Rectangle  # noqa: E402

# Палитра: категориальные цвета в фиксированном порядке, последовательная шкала — один
# оттенок (синий), нейтральные цвета для осей и сетки.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
BLUES = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
    "lines.linewidth": 2.0, "figure.dpi": 110,
})


def _grid2d(problem, n=220):
    xs = np.linspace(problem.lo[0], problem.hi[0], n)
    ys = np.linspace(problem.lo[1], problem.hi[1], n)
    X, Y = np.meshgrid(xs, ys)
    Z = np.array([[problem.f(np.array([x, y])) for x in xs] for y in ys])
    return X, Y, Z


def contour(ax, problem, n=220, cache=None):
    X, Y, Z = cache if cache is not None else _grid2d(problem, n)
    zmin = np.nanmin(Z)
    levels = np.quantile(Z, np.linspace(0, 1, 26) ** 1.8)
    levels = np.unique(levels)
    ax.contourf(X, Y, Z, levels=levels, cmap=BLUES.reversed(), alpha=0.9)
    ax.contour(X, Y, Z, levels=levels[::3], colors="white", linewidths=0.4, alpha=0.6)
    ax.set_xlim(problem.lo[0], problem.hi[0])
    ax.set_ylim(problem.lo[1], problem.hi[1])
    ax.set_aspect("equal", adjustable="box")
    ax.grid(False)
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    return (X, Y, Z), zmin


# ------------------------------------------------------------------ 1D: метод ломаных


def plot_piyavsky(res, f, a, b, snapshot=None, title="Метод ломаных", xlabel="x"):
    s = snapshot if snapshot is not None else {"xs": res.points, "fs": res.values, "L": res.L,
                                                 "next": None, "lb": res.lower_bound}
    from .methods.piyavsky import polyline_points
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9, 6.4), height_ratios=[3, 1.2])
    xx = np.linspace(a, b, 1500)  # только для рисования графика функции
    ax.plot(xx, [f(x) for x in xx], color=INK2, lw=1.6, label="f(x)")
    px, py = polyline_points(s["xs"], s["fs"], s["L"])
    ax.plot(px, py, color=SERIES[1], lw=1.2, label=f"ломаная (L = {s['L']:.4g})")
    ax.scatter(s["xs"], s["fs"], s=14, color=SERIES[0], zorder=3, label="испытания")
    k = int(np.argmin(s["fs"]))
    ax.scatter([s["xs"][k]], [s["fs"][k]], s=90, color=SERIES[7], edgecolor="white",
               linewidth=2, zorder=4, label="лучшая точка")
    if s.get("next") is not None:
        ax.axvline(s["next"], color=SERIES[2], lw=1, ls="--", label="следующее испытание")
    ax.axhline(s["lb"], color=MUTED, lw=1, ls=":", label="нижняя оценка min")
    lo = min(np.min(py), s["lb"])
    hi = max(f(x) for x in xx)
    ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.legend(loc="best", fontsize=8, ncol=2)
    gaps = np.maximum(np.asarray(res.gap_history), 1e-16)
    ax2.semilogy(gaps, color=SERIES[0], lw=1.6)
    ax2.set_xlabel("итерация")
    ax2.set_ylabel("f_best − нижняя оценка")
    fig.tight_layout()
    return fig


def plot_golden(f, a, b, hist, title="Золотое сечение"):
    fig, ax = plt.subplots(figsize=(9, 3.6))
    xx = np.linspace(a, b, 1000)
    ax.plot(xx, [f(x) for x in xx], color=INK2, lw=1.6)
    vals = [f(x) for x in xx]
    y0, y1 = min(vals), max(vals)
    for i, (l, r) in enumerate(hist[:12]):
        y = y1 - (i + 1) * (y1 - y0) / 14
        ax.plot([l, r], [y, y], color=SERIES[0], lw=2, solid_capstyle="round")
    ax.set_title(title)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ многомерные методы


def plot_run_2d(problem, res, snapshot_index=None, cache=None, title=None):
    fig, ax = plt.subplots(figsize=(6.4, 6))
    contour(ax, problem, cache=cache)
    key = res.method
    if res.extra.get("rectangles") is not None and snapshot_index is None:
        R = res.extra["rectangles"]
        lo, w = problem.lo, problem.width
        for c0, c1, s0, s1 in R:
            ax.add_patch(Rectangle((lo[0] + (c0 - s0 / 2) * w[0], lo[1] + (c1 - s1 / 2) * w[1]),
                                   s0 * w[0], s1 * w[1], fill=False, lw=0.35, ec="white", alpha=0.8))
        ax.scatter(lo[0] + R[:, 0] * w[0], lo[1] + R[:, 1] * w[1], s=3, color=SERIES[1], zorder=3)
    elif res.snapshots:
        i = len(res.snapshots) - 1 if snapshot_index is None else min(snapshot_index, len(res.snapshots) - 1)
        S = res.snapshots[i]
        if key.startswith("Разбиение") and S.shape[1] == 4:
            lo, w = problem.lo, problem.width
            for c0, c1, s0, s1 in S:
                ax.add_patch(Rectangle((lo[0] + (c0 - s0 / 2) * w[0], lo[1] + (c1 - s1 / 2) * w[1]),
                                       s0 * w[0], s1 * w[1], fill=False, lw=0.35, ec="white"))
            ax.scatter(lo[0] + S[:, 0] * w[0], lo[1] + S[:, 1] * w[1], s=3, color=SERIES[1])
        elif key.startswith("Нелдер") and len(S) == 3:
            ax.add_patch(Polygon(S, closed=True, fill=False, ec=SERIES[1], lw=2))
            # след: несколько предыдущих симплексов
            for T in res.snapshots[max(0, i - 15):i]:
                ax.add_patch(Polygon(T, closed=True, fill=False, ec=SERIES[1], lw=0.6, alpha=0.35))
        elif len(S) > 1:
            ax.scatter(S[:, 0], S[:, 1], s=22, color=SERIES[1], edgecolor="white", linewidth=0.8,
                       zorder=3, label="популяция")
    if res.trajectory:
        T = np.array(res.trajectory)
        if snapshot_index is not None and res.snapshots:
            frac = (snapshot_index + 1) / len(res.snapshots)
            T = T[: max(1, int(frac * len(T)))]
        ax.plot(T[:, 0], T[:, 1], color=SERIES[3], lw=1.4, zorder=4, label="лучшая точка (след)")
        ax.scatter([T[-1, 0]], [T[-1, 1]], s=90, color=SERIES[7], edgecolor="white", lw=2, zorder=5,
                   label="найденный минимум")
    if problem.x_opt is not None and problem.dim == 2:
        ax.scatter([problem.x_opt[0]], [problem.x_opt[1]], marker="x", s=80, color="white",
                   linewidths=2.5, zorder=6, label="известный минимум")
    ax.set_title(title or f"{res.method}\n{problem.name}")
    ax.legend(loc="upper right", fontsize=7.5, facecolor="white", framealpha=0.85, frameon=True)
    fig.tight_layout()
    return fig


def plot_convergence(results: dict, f_opt=None, title="Сходимость", ax=None):
    """results: {подпись: Result}. Не больше 8 серий (фиксированный порядок цветов)."""
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(7, 4))
    for i, (name, r) in enumerate(list(results.items())[:8]):
        y = np.asarray(r.history_f, float)
        if f_opt is not None:
            y = np.maximum(y - f_opt, 1e-16)
        ax.plot(r.history_nfev, y, color=SERIES[i], lw=2, label=name)
    ax.set_xscale("log")
    ax.set_yscale("log" if f_opt is not None else "symlog")
    ax.set_xlabel("вычислений f")
    ax.set_ylabel("f_best − f*" if f_opt is not None else "f_best")
    ax.set_title(title)
    ax.legend(fontsize=8)
    if own:
        fig.tight_layout()
        return fig


def plot_curves_grouped(curves, grid, fkey, groups, title):
    """Малые кратные: по одному графику на группу методов (≤ 4 серий в каждом)."""
    from .methods import METHODS
    k = len(groups)
    cols = min(3, k)
    rows = int(np.ceil(k / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.3 * cols, 3.2 * rows), sharey=True, squeeze=False)
    for ax, (gname, keys) in zip(axes.ravel(), groups.items()):
        for i, key in enumerate(keys):
            y = np.maximum(curves[(fkey, key)], 1e-16)
            ax.plot(grid, y, color=SERIES[i], lw=2, label=METHODS[key]["name"])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(gname, fontsize=10)
        ax.legend(fontsize=7)
        ax.set_xlabel("вычислений f")
    for ax in axes.ravel()[k:]:
        ax.axis("off")
    axes[0, 0].set_ylabel("медиана f_best − f*")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_heatmap(summary_df, value="median_error", title="Медианная ошибка f_best − f* (log10)"):
    piv = summary_df.pivot(index="method", columns="function", values=value)
    piv = piv.loc[piv.mean(axis=1).sort_values().index] if value != "success" else piv
    data = np.log10(np.maximum(piv.values.astype(float), 1e-16)) if value != "success" else piv.values
    fig, ax = plt.subplots(figsize=(1.25 * piv.shape[1] + 4, 0.42 * piv.shape[0] + 1.8))
    cmap = BLUES if value == "success" else BLUES
    im = ax.imshow(data, cmap=cmap, aspect="auto")
    ax.set_xticks(range(piv.shape[1]), [c.replace(", смещённая", "") for c in piv.columns],
                  rotation=30, ha="right")
    ax.set_yticks(range(piv.shape[0]), piv.index)
    ax.grid(False)
    vmin, vmax = np.nanmin(data), np.nanmax(data)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            txt = f"{v:.0f}%" if value == "success" else f"{v:.1f}"
            dark = (v - vmin) / (vmax - vmin + 1e-12) > 0.55
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.5,
                    color="white" if dark else INK)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ TSP


def plot_tour(points, tour, title, ax=None, depot=0, labels=False):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(5.5, 5.2))
    t = np.r_[tour, tour[0]]
    ax.plot(points[t, 0], points[t, 1], color=SERIES[0], lw=1.6, zorder=2)
    ax.scatter(points[:, 0], points[:, 1], s=26, color=SERIES[0], edgecolor="white", lw=1, zorder=3)
    ax.scatter([points[depot, 0]], [points[depot, 1]], s=120, marker="s", color=SERIES[1],
               edgecolor="white", lw=1.5, zorder=4)
    if labels:
        for i, (x, y) in enumerate(points):
            ax.annotate(str(i), (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7, color=INK2)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(title, fontsize=10)
    if own:
        fig.tight_layout()
        return fig


def plot_pheromone(points, tau, tour, title="Феромон на рёбрах"):
    fig, ax = plt.subplots(figsize=(5.5, 5.2))
    n = len(points)
    tmax = tau.max()
    for i in range(n):
        for j in range(i + 1, n):
            w = tau[i, j] / tmax
            if w > 0.05:
                ax.plot(points[[i, j], 0], points[[i, j], 1], color=SERIES[0], lw=0.4 + 3.5 * w,
                        alpha=0.15 + 0.75 * w, zorder=1)
    ax.scatter(points[:, 0], points[:, 1], s=26, color=SERIES[1], edgecolor="white", zorder=3)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return fig


def plot_tsp_convergence(results: dict, exact=None, title="Длина лучшего маршрута"):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, (name, r) in enumerate(list(results.items())[:8]):
        ax.plot(r.history_nfev, r.history, color=SERIES[i], lw=2, label=name)
    if exact is not None:
        ax.axhline(exact, color=INK2, ls="--", lw=1, label="оптимум (Хелд–Карп)")
    ax.set_xscale("log")
    ax.set_xlabel("оценок маршрутов")
    ax.set_ylabel("длина")
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ Лагранж


def plot_lagrange_2d(res, span=None):
    import sympy as sp
    if len(res.variables) != 2:
        return None
    X = sorted(res.f_sym.free_symbols | set().union(*[g.free_symbols for g in res.g_sym]),
               key=lambda s: res.variables.index(str(s)))
    pts = np.array([c.x for c in res.candidates]) if res.candidates else np.zeros((1, 2))
    R = span or max(1.5, 1.4 * np.max(np.abs(pts)) + 0.5)
    xs = np.linspace(-R, R, 400)
    A, B = np.meshgrid(xs, xs)
    fnum = sp.lambdify(X, res.f_sym, "numpy")
    F = fnum(A, B) * np.ones_like(A)
    fig, ax = plt.subplots(figsize=(6.2, 5.8))
    ax.contourf(A, B, F, levels=30, cmap=BLUES.reversed(), alpha=0.85)
    ax.contour(A, B, F, levels=15, colors="white", linewidths=0.4, alpha=0.6)
    for g in res.g_sym:
        G = sp.lambdify(X, g, "numpy")(A, B) * np.ones_like(A)
        ax.contour(A, B, G, levels=[0], colors=[SERIES[1]], linewidths=2.2)
    for c in res.candidates:
        mk = "^" if "max" in c.label else ("v" if "min" in c.label else "o")
        col = SERIES[7] if c.kind == "нерегулярная" else INK
        ax.scatter([c.x[0]], [c.x[1]], marker=mk, s=110, color=col, edgecolor="white", lw=1.5, zorder=5)
        ax.annotate(f"f = {c.f:.4g}", c.x, xytext=(6, 6), textcoords="offset points", fontsize=8,
                    color=INK, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xlabel(res.variables[0])
    ax.set_ylabel(res.variables[1])
    ax.set_title("Линии уровня f, ограничение g = 0 (оранжевое),\n▲ max, ▼ min, красные — нерегулярные точки",
                 fontsize=9.5)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ прикладная задача


def plot_city(model, S=None, labels=None, routes=None, title="Город: клиенты, склады, маршруты"):
    fig, ax = plt.subplots(figsize=(7, 7))
    lo, hi = model.data["city_km"]
    xs = np.linspace(lo, hi, 160)
    A, B = np.meshgrid(xs, xs)
    rent = model.rent(np.dstack([A, B]))
    im = ax.contourf(A, B, rent, levels=12, cmap=BLUES, alpha=0.35)
    fig.colorbar(im, ax=ax, shrink=0.7, label="аренда склада, ₽/день")
    for z in model.data["forbidden"]:
        ax.add_patch(Circle((z["x"], z["y"]), z["r"], fc="#e1e0d9", ec=INK2, lw=1, hatch="//", alpha=0.9))
        ax.annotate(z["name"], (z["x"], z["y"]), ha="center", va="center", fontsize=8, color=INK)
    cols = [SERIES[i % 8] for i in range(model.K)]
    c_of = (lambda i: cols[labels[i]]) if labels is not None else (lambda i: INK2)
    sizes = 10 + 2.2 * model.w
    ax.scatter(model.C[:, 0], model.C[:, 1], s=sizes, c=[c_of(i) for i in range(len(model.C))],
               edgecolor="white", lw=1, zorder=3)
    if routes:
        for r in routes:
            pts, tour = r["points"], r["best"].tour
            t = np.r_[tour, tour[0]]
            ax.plot(pts[t, 0], pts[t, 1], color=cols[r["warehouse"]], lw=1.6, zorder=2)
    if S is not None:
        for j, s in enumerate(S):
            ax.scatter([s[0]], [s[1]], marker="s", s=220, color=cols[j], edgecolor=INK, lw=1.5, zorder=5)
            ax.annotate(f"Склад {j + 1}", s, xytext=(8, -14), textcoords="offset points", fontsize=9,
                        fontweight="bold", color=INK)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("км")
    ax.set_ylabel("км")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_stage1_table_chart(rows, title="Этап 1: затраты сети складов (медиана и лучший из запусков)"):
    fig, ax = plt.subplots(figsize=(8, 0.38 * len(rows) + 1.4))
    names = [r["method"] for r in rows][::-1]
    med = np.array([r["median"] for r in rows][::-1])
    best = np.array([r["best"] for r in rows][::-1])
    worst = np.array([r["worst"] for r in rows][::-1])
    y = np.arange(len(rows))
    ax.hlines(y, best, worst, color=AXIS, lw=3)
    ax.scatter(best, y, color=SERIES[0], s=36, zorder=3, label="лучший")
    ax.scatter(med, y, color=SERIES[1], s=36, zorder=3, label="медиана")
    ax.set_yticks(y, names)
    ax.set_xlabel("₽ в день")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    return fig


def plot_staffing(s4):
    K = len(s4["W"])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(K)
    cont = s4["continuous"].x
    ax.bar(x - 0.2, cont, width=0.38, color=SERIES[0], label="Лагранж (непрерывно)")
    ax.bar(x + 0.2, s4["dp_plan"], width=0.38, color=SERIES[1], label="ДП (целые часы)")
    for i in range(K):
        ax.annotate(f"{cont[i]:.2f}", (x[i] - 0.2, cont[i]), ha="center", va="bottom", fontsize=8)
        ax.annotate(f"{s4['dp_plan'][i]}", (x[i] + 0.2, s4["dp_plan"][i]), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, [f"Зона склада {k + 1}" for k in range(K)])
    ax.set_ylabel("курьеро-часов")
    ax.set_title("Этап 4: распределение курьеро-часов")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig
