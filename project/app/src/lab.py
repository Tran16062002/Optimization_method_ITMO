"""Лаборатория методов (отдельные методы курса на тестовых задачах): графики и отчёт в out/.

    python lab.py all                         # всё сразу + out/report.md
    python lab.py piyavsky "x + sin(3.14159*x)" -5 5 --eps 0.01
    python lab.py lagrange --variant 16       # вариант из методички (1..20)
    python lab.py lagrange --f "x*y" --g "x^2 + 4*y^2 = 8"
    python lab.py bench --dim 2 --budget 3000 --seeds 10
    python lab.py tsp --n 14
    python lab.py dp
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
# Журнал содержит кириллицу и символы ₽, λ, μ: в консоли Windows (cp1251/cp866) или при
# перенаправлении вывода в файл без этого возможна ошибка UnicodeEncodeError.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
sys.path.insert(0, str(ROOT))

from optilab import expr as E  # noqa: E402
from optilab import plots  # noqa: E402
from optilab.benchmark import benchmark, ranking, summary  # noqa: E402
from optilab.functions import get_problem  # noqa: E402
from optilab.methods import METHODS, run  # noqa: E402
from optilab.methods.dp import all_optimal_plans, allocate_resource, brute_force  # noqa: E402
from optilab.methods.lagrange import solve_lagrange  # noqa: E402
from optilab.methods.piyavsky import golden_section, piyavsky  # noqa: E402
from optilab.methods.tsp import TSP_METHODS, distance_matrix, held_karp, nearest_neighbor  # noqa: E402

GROUPS = {
    "Локальные и детерминированные": ["gradient", "nelder_mead", "direct"],
    "Эволюционные": ["genetic", "evolution", "de"],
    "Траекторные": ["annealing", "tabu"],
    "Роевые: частицы и муравьи": ["pso", "ants"],
    "Роевые: пчёлы и кукушки": ["bees", "cuckoo"],
}


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def save(fig, out, name):
    if fig is None:
        return None
    p = out / name
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plots.plt.close(fig)
    return name


# ------------------------------------------------------------------ команды


def cmd_piyavsky(args, out):
    e = E.parse(args.expr)
    f = (lambda x: float(e(x)))
    res = piyavsky(f, args.a, args.b, eps=args.eps, L=args.L, r=args.r, maximize=args.max)
    gx, gf, git, hist = golden_section(f, args.a, args.b, eps=1e-6)
    print(f"Функция: {args.expr} на [{args.a}, {args.b}], eps = {args.eps}")
    print(f"Метод ломаных: x* = {res.x:.6f}, f(x*) = {res.f:.6f}, нижняя оценка = {res.lower_bound:.6f}")
    print(f"  итераций: {res.nit}, вычислений f: {res.nfev}, L = {res.L:.4g}, "
          f"время: {res.time * 1000:.2f} мс ({res.message})")
    print(f"Золотое сечение (для сравнения, локальный метод): x = {gx:.6f}, f = {gf:.6f}")
    name = save(plots.plot_piyavsky(res, f, args.a, args.b, title=f"Метод ломаных: {args.expr}"),
                out, getattr(args, "fig", "piyavsky.png"))
    return {"res": res, "golden": (gx, gf, git), "fig": name, "expr": args.expr,
            "a": args.a, "b": args.b, "eps": args.eps}


def cmd_lagrange(args, out):
    if args.variant:
        v = json.load(open(ROOT.parent / "data" / "lagrange_variants.json", encoding="utf-8"))[args.variant - 1]
        f, g = v["f"], v["g"]
    else:
        f, g = args.f, args.g
    res = solve_lagrange(f, g, n_starts=args.starts)
    print(f"f = {f};  ограничения: {'; '.join(g)}")
    print(f"L = {res.L_latex}")
    for c in res.candidates:
        lam = "—" if c.lam is None else np.array2string(c.lam, precision=5)
        print(f"  {c.pretty:32s} f = {c.f + 0:.6g}  λ = {lam}  [{c.kind}] {c.nature}. {c.label}")
    name = save(plots.plot_lagrange_2d(res), out, f"lagrange_{args.variant or 'custom'}.png")
    return {"res": res, "f": f, "g": g, "fig": name, "variant": args.variant}


def cmd_bench(args, out):
    fns = args.functions.split(",")
    df, curves, grid = benchmark(fns, dim=args.dim, budget=args.budget, seeds=range(args.seeds),
                                 progress=lambda p, s: print(f"\r{100 * p:5.1f}%  {s:60s}", end=""))
    print()
    s = summary(df)
    r = ranking(df)
    df.to_csv(out / f"bench_{args.dim}d_runs.csv", index=False)
    s.to_csv(out / f"bench_{args.dim}d_summary.csv", index=False)
    print(r.to_string(index=False))
    figs = [save(plots.plot_heatmap(s), out, f"bench_{args.dim}d_heatmap.png"),
            save(plots.plot_heatmap(s, "success", "Доля успешных запусков (ошибка ≤ 1e-4), %"),
                 out, f"bench_{args.dim}d_success.png")]
    for fn in ("rastrigin", "rosenbrock"):
        if fn in fns:
            figs.append(save(plots.plot_curves_grouped(
                curves, grid, fn, GROUPS, f"Сходимость: {get_problem(fn, args.dim).name}, медиана "
                f"по {args.seeds} запускам"), out, f"bench_{args.dim}d_conv_{fn}.png"))
    # пример траекторий на функции Химмельблау/Растригина
    p = get_problem("rastrigin", 2, shift=True)
    cache = plots._grid2d(p)
    for key in ("nelder_mead", "pso", "direct"):
        rr = run(key, p, max_evals=600, seed=1)
        figs.append(save(plots.plot_run_2d(p, rr, cache=cache), out, f"run2d_{key}.png"))
    return {"summary": s, "ranking": r, "figs": figs, "dim": args.dim, "budget": args.budget,
            "seeds": args.seeds}


def cmd_tsp(args, out):
    rng = np.random.default_rng(args.seed)
    P = rng.random((args.n, 2)) * 100
    D = distance_matrix(P)
    exact = held_karp(D) if args.n <= 16 else None
    res = {"Ближайший сосед": nearest_neighbor(D)}
    for key, (name, func) in TSP_METHODS.items():
        runs = [func(D, max_evals=args.budget, seed=s) for s in range(args.runs)]
        best = min(runs, key=lambda r: r.length)
        best.extra["all"] = [r.length for r in runs]
        res[name] = best
    rows = []
    for name, r in res.items():
        hits = ""
        if exact is not None and "all" in r.extra:
            hits = f"{sum(abs(l - exact.length) < 1e-6 for l in r.extra['all'])}/{len(r.extra['all'])}"
        rows.append([name, f"{r.length:.2f}", hits, f"{1000 * r.time:.0f}"])
    if exact is not None:
        rows.append(["Хелд–Карп (ДП, точно)", f"{exact.length:.2f}", "—", f"{1000 * exact.time:.0f}"])
    print(md_table(["Метод", "Длина", "Оптимум найден", "Время, мс"], rows))
    figs = [save(plots.plot_tsp_convergence({k: v for k, v in res.items() if k != "Ближайший сосед"},
                                            exact.length if exact else None), out, "tsp_convergence.png"),
            save(plots.plot_pheromone(P, res["Муравьиный алгоритм"].extra["pheromone"],
                                      res["Муравьиный алгоритм"].tour,
                                      "Феромон после работы муравьиного алгоритма"), out, "tsp_pheromone.png")]
    fig, axes = plots.plt.subplots(1, 3, figsize=(14, 4.8))
    plots.plot_tour(P, res["Ближайший сосед"].tour, f"Ближайший сосед: {res['Ближайший сосед'].length:.1f}", axes[0])
    plots.plot_tour(P, res["Муравьиный алгоритм"].tour, f"Муравьи: {res['Муравьиный алгоритм'].length:.1f}", axes[1])
    if exact is not None:
        plots.plot_tour(P, exact.tour, f"Оптимум (Хелд–Карп): {exact.length:.1f}", axes[2])
    fig.tight_layout()
    figs.append(save(fig, out, "tsp_tours.png"))
    return {"rows": rows, "figs": figs, "n": args.n}


def cmd_dp(args, out):
    income = [[0, 3, 5, 6, 7], [0, 2, 5, 7, 8], [0, 1, 4, 6, 9]]
    opt, plan, value, actions = allocate_resource(income, 4)
    bf, bf_plans = brute_force(income, 4)
    plans = all_optimal_plans(actions, 4)
    print(f"Максимальный доход: {opt}; один план: {plan}; все оптимальные: {plans}; перебор: {bf}, {bf_plans}")
    for k in range(3):
        print(f"V_{k + 1}: {value[k]}   A_{k + 1}: {actions[k]}")
    return {"opt": opt, "plan": plan, "plans": plans, "value": value, "actions": actions, "bf": bf}


# ------------------------------------------------------------------ отчёт


def fmt_e(v):
    return f"{v:.2e}" if v != 0 else "0"


def cmd_all(args, out):
    ns = argparse.Namespace
    P = cmd_piyavsky(ns(expr="x + sin(3.14159*x)", a=-5.0, b=5.0, eps=0.01, L=None, r=2.0, max=False,
                        fig="piyavsky_sin.png"), out)
    P2 = cmd_piyavsky(ns(expr="10 + x^2 - 10*cos(2*pi*x)", a=-4.0, b=4.5, eps=0.01, L=None, r=2.0,
                         max=False, fig="piyavsky_rastrigin.png"), out)
    LG = [cmd_lagrange(ns(variant=v, f=None, g=None, starts=200), out) for v in (1, 16, 19)]
    B = cmd_bench(ns(functions="sphere,rosenbrock,rastrigin,ackley,griewank,levy,schwefel,himmelblau",
                     dim=2, budget=args.budget, seeds=args.seeds), out)
    B10 = cmd_bench(ns(functions="sphere,rosenbrock,rastrigin,ackley,griewank,levy",
                       dim=10, budget=10000, seeds=3), out)
    T = cmd_tsp(ns(n=14, seed=1, budget=20000, runs=5), out)
    DP = cmd_dp(ns(), out)
    write_report(out, P, P2, LG, B, B10, T, DP)
    print(f"\nОтчёт: {out / 'report.md'}")


def write_report(out, P, P2, LG, B, B10, T, DP):
    L = ["# OptiLab — лаборатория методов: результаты расчётов", "",
         "Файл сформирован командой `python src/lab.py all`. Все методы реализованы вручную "
         "(NumPy; SymPy — только для символьного дифференцирования в методе Лагранжа).", ""]
    L += ["## 1. Метод ломаных (лабораторная работа №2)", ""]
    for X in (P, P2):
        r = X["res"]
        L += [f"**f(x) = {X['expr']}**, отрезок [{X['a']}, {X['b']}], ε = {X['eps']}.", "",
              md_table(["Показатель", "Значение"], [
                  ["x*", f"{r.x:.6f}"], ["f(x*)", f"{r.f:.6f}"], ["нижняя оценка min f", f"{r.lower_bound:.6f}"],
                  ["итераций", r.nit], ["вычислений f", r.nfev], ["оценка L", f"{r.L:.4g}"],
                  ["время", f"{1000 * r.time:.2f} мс"],
                  ["золотое сечение (локальный метод)", f"x = {X['golden'][0]:.4f}, f = {X['golden'][1]:.4f}"]]),
              "", f"![]({X['fig']})", ""]
    L += ["## 2. Метод множителей Лагранжа (лабораторная работа №3)", ""]
    for X in LG:
        r = X["res"]
        L += [f"**Вариант {X['variant']}.** f = `{X['f']}`, ограничения: `{'; '.join(X['g'])}`", "",
              f"L = ${r.L_latex}$", "",
              md_table(["Точка", "f", "λ", "Тип", "Характер", "Итог"],
                       [[c.pretty, f"{c.f + 0:.6g}", "—" if c.lam is None else
                         ", ".join(f"{v:.4g}" for v in c.lam), c.kind, c.nature, c.label]
                        for c in r.candidates]), ""]
        if X["fig"]:
            L += [f"![]({X['fig']})", ""]
    for BB in (B, B10):
        L += [f"## 3. Сравнение методов: {BB['dim']}D, бюджет {BB['budget']} вычислений f, "
              f"{BB['seeds']} запусков", "",
              "Функции смещены (кроме Швефеля), чтобы минимум не совпадал с центром области. "
              "Успех — ошибка f_best − f* ≤ 1e-4.", "",
              md_table(["Место", "Метод", "Средний ранг", "Успехов, %", "Время, мс"],
                       [[i + 1, r.method, f"{r.avg_rank:.2f}", f"{r.success:.0f}", f"{r.time_ms:.0f}"]
                        for i, r in BB["ranking"].iterrows()]), ""]
        piv = BB["summary"].pivot(index="method", columns="function", values="median_error")
        L += ["Медианная ошибка:", "",
              md_table(["Метод"] + [c.replace(", смещённая", "") for c in piv.columns],
                       [[m] + [fmt_e(v) for v in piv.loc[m]] for m in piv.index]), ""]
        L += [f"![]({f})" for f in BB["figs"] if f] + [""]
    L += ["## 4. Задача коммивояжёра (14 городов)", "",
          md_table(["Метод", "Длина", "Оптимум найден", "Время, мс"], T["rows"]), ""]
    L += [f"![]({f})" for f in T["figs"]] + [""]
    L += ["## 5. Динамическое программирование (пример из методички)", "",
          f"Максимальный доход {DP['opt']}, оптимальные планы: {DP['plans']} (совпадает с полным перебором: "
          f"{DP['bf']}).", ""]
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description="OptiLab — методы оптимизации")
    ap.add_argument("--out", default="lab_out")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("piyavsky", help="метод ломаных")
    p.add_argument("expr")
    p.add_argument("a", type=float)
    p.add_argument("b", type=float)
    p.add_argument("--eps", type=float, default=0.01)
    p.add_argument("--L", type=float, default=None, help="константа Липшица (по умолчанию — оценка)")
    p.add_argument("--r", type=float, default=2.0, help="коэффициент надёжности оценки L")
    p.add_argument("--max", action="store_true", help="искать максимум")
    p = sub.add_parser("lagrange", help="метод множителей Лагранжа")
    p.add_argument("--variant", type=int)
    p.add_argument("--f")
    p.add_argument("--g", action="append")
    p.add_argument("--starts", type=int, default=200)
    p = sub.add_parser("bench", help="сравнение методов")
    p.add_argument("--functions", default="sphere,rosenbrock,rastrigin,ackley,griewank,levy,schwefel,himmelblau")
    p.add_argument("--dim", type=int, default=2)
    p.add_argument("--budget", type=int, default=3000)
    p.add_argument("--seeds", type=int, default=10)
    p = sub.add_parser("tsp", help="задача коммивояжёра")
    p.add_argument("--n", type=int, default=14)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--budget", type=int, default=20000)
    p.add_argument("--runs", type=int, default=5)
    sub.add_parser("dp", help="ДП: распределение ресурса (пример из методички)")
    p = sub.add_parser("all", help="всё сразу и отчёт")
    p.add_argument("--budget", type=int, default=3000)
    p.add_argument("--seeds", type=int, default=10)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.cmd == "lagrange" and not args.variant and not (args.f and args.g):
        ap.error("укажите --variant N или --f и --g")
    {"piyavsky": cmd_piyavsky, "lagrange": cmd_lagrange, "bench": cmd_bench, "tsp": cmd_tsp,
     "dp": cmd_dp, "all": cmd_all}[args.cmd](args, out)


if __name__ == "__main__":
    main()
