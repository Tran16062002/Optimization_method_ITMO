"""Файловый интерфейс решения задачи доставки.

    python src/cli.py solve --input data/delivery.json --output results
    python src/cli.py solve --input data/delivery.json --output results --set fleet.capacity=150
    python src/cli.py sensitivity --input data/delivery.json --output results
    python src/cli.py verify --input data/delivery.json
    python src/cli.py params --input data/delivery.json --output results

Результаты solve: results/result.json (переменные, критерии, проверки ограничений, время,
итерации), results/log.txt (журнал расчёта), results/summary.md и графики *.png.
Коды возврата: 0 — успех, 2 — ошибка во входных данных, 3 — задача несовместна.
"""
from __future__ import annotations

import argparse
import copy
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

from optilab import plots  # noqa: E402
from optilab.delivery import plots as dplots  # noqa: E402
from optilab.delivery.data import InputError, load, validate  # noqa: E402
from optilab.delivery.pipeline import solve_all  # noqa: E402


def set_param(data: dict, assignment: str):
    """--set fleet.capacity=150  /  --set sources.0.supply=500"""
    if "=" not in assignment:
        raise InputError([f"--set {assignment}: ожидается путь=значение"])
    path, value = assignment.split("=", 1)
    keys = path.split(".")
    obj = data
    for k in keys[:-1]:
        obj = obj[int(k)] if isinstance(obj, list) else obj.setdefault(k, {})
    last = keys[-1]
    v = json.loads(value) if value[:1] in "[{\"" or value.replace(".", "", 1).replace("-", "", 1).isdigit() \
        or value in ("true", "false") else value
    if isinstance(obj, list):
        obj[int(last)] = v
    else:
        obj[last] = v


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return round(float(o), 6)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def result_json(R) -> dict:
    m, s1, s2, s3, s4, s5 = (R["model"], R["stage1"], R["stage2"], R["stage3"], R["stage4"], R["stage5"])
    ch = s4["chosen"]
    return _jsonable({
        "status": "ok" if all(R["checks"].values()) else "constraints_violated",
        "total_cost_per_day": sum(R["total"].values()),
        "cost_breakdown_per_day": R["total"],
        "constraints_satisfied": R["checks"],
        "stage1_location": {
            "warehouses_km": s1["P"], "assignment": {m.ids[i]: int(s1["labels"][i]) + 1 for i in range(len(m.ids))},
            "criterion_F1": s1["F"], "parts": s1["parts"],
            "methods": {k: {kk: v[kk] for kk in ("method", "best", "median", "worst", "time_ms", "nfev", "iterations")}
                        for k, v in s1["rows"].items()}},
        "stage2_transport_lp": {"flows": s2["X"], "warehouse_demand": s2["b"], "cost_per_day": s2["cost"],
                                "simplex_iterations": s2["iterations"], "shadow_prices_supply": s2["duals"],
                                "linprog_check": s2["linprog"]},
        "stage3_replenishment": {"batch_size": s3["Q"], "batch_wilson": s3["Q_wilson"], "lambda": s3["lam"],
                                 "constraint_active": s3["active"], "cost_horizon": s3["cost"],
                                 "capital_used": s3["capital_used"], "capital_limit": s3["B"],
                                 "newton_iterations": len(s3["steps"]),
                                 "piyavsky_check_lambda": s3["piyavsky"].x if s3["piyavsky"] else None},
        "stage4_routes": {
            "principle": s4["principle"], "chosen_alpha": ch["alpha"], "expected_cost": ch["expected"],
            "plan_cost": ch["plan_cost"], "worst_cost": ch["worst"], "p_return_trip": ch["p_any"],
            "routes": [{"warehouse": p["warehouse"] + 1, "stops": [m.ids[p["idx"][i]] for i in r],
                        "load_plan": float(s4["q"][p["idx"][r]].sum()),
                        "km": float(np.sum(p["D"][np.r_[0, np.asarray(r) + 1], np.r_[np.asarray(r) + 1, 0]]))}
                       for p in ch["plan"] for r in p["routes"]],
            "principles": [{"alpha": c["alpha"], "routes": c["routes"], "km": c["km"], "plan_cost": c["plan_cost"],
                            "expected": c["expected"], "worst": c["worst"], "p_return_trip": c["p_any"]}
                           for c in s4["candidates"]],
            "methods": s4["compare"]},
        "stage5_departure": [{"warehouse": r["warehouse"] + 1, "route": r["route"] + 1, "departure_h": r["piyavsky"].x,
                              "cost": r["piyavsky"].f, "hours": r["hours"], "return_h": r["return"],
                              "iterations": r["piyavsky"].nit, "golden_section_h": r["golden"][0],
                              "golden_section_cost": r["golden"][1]} for r in s5],
    })


def save_fig(fig, path):
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plots.plt.close(fig)
    return path.name


def cmd_solve(args):
    data = load(args.input)
    for a in args.set or []:
        set_param(data, a)
    validate(data)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    R = solve_all(data, quick=args.quick)
    (out / "log.txt").write_text(R["log"].text(), encoding="utf-8")
    print(R["log"].text())
    if not R["ok"]:
        print("\nЗадача несовместна — см. log.txt", file=sys.stderr)
        return 3
    (out / "result.json").write_text(json.dumps(result_json(R), ensure_ascii=False, indent=1), encoding="utf-8")
    m, s1, s2, s3, s4, s5 = (R["model"], R["stage1"], R["stage2"], R["stage3"], R["stage4"], R["stage5"])
    figs = [save_fig(dplots.city_map(m, s1, s2, s4), out / "map.png"),
            save_fig(dplots.stage1_methods(s1), out / "stage1_methods.png"),
            save_fig(dplots.convergence_stage1(s1), out / "stage1_convergence.png"),
            save_fig(dplots.eoq_chart(s3), out / "stage3_eoq.png"),
            save_fig(dplots.principles_chart(s4), out / "stage4_principles.png"),
            save_fig(dplots.routes_detail(m, s1, s4), out / "stage4_routes.png"),
            save_fig(dplots.departure(m, max(s5, key=lambda r: r["length"])), out / "stage5_departure.png"),
            save_fig(dplots.cost_breakdown(R["total"]), out / "cost_breakdown.png")]
    if not args.quick:
        figs.append(save_fig(dplots.vrp_convergence(m, s1, s4, data["methods"]["stage4"]["budget"],
                                                    data["methods"]["seed"]), out / "stage4_convergence.png"))
    md = ["# Результаты расчёта", "", "```", R["log"].text(), "```", ""] + [f"![]({f})" for f in figs]
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    total = sum(R["total"].values())
    print(f"\nКритерий: затраты сети F = {total:,.2f} ₽/день".replace(",", " ")
          + ("; все ограничения выполнены" if all(R["checks"].values()) else "; ЕСТЬ НАРУШЕНИЯ ОГРАНИЧЕНИЙ"))
    print(f"Результаты: {out / 'result.json'}, журнал: {out / 'log.txt'}, графики: {len(figs)} файлов")
    return 0


def cmd_sensitivity(args):
    """Анализ чувствительности: вместимость машины и лимит оборотного капитала."""
    base = load(args.input)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rows_q, rows_b = [], []
    for Q in args.capacity:
        d = copy.deepcopy(base)
        d["fleet"]["capacity"] = Q
        d["methods"]["stage1"]["compare"] = [d["methods"]["stage1"]["method"]]
        d["methods"]["stage4"]["compare"] = []
        R = solve_all(d, quick=True)
        c = R["stage4"]["chosen"]
        rows_q.append({"capacity": Q, "routes": c["routes"], "km": c["km"], "expected": c["expected"],
                       "worst": c["worst"], "p": c["p_any"], "alpha": c["alpha"], "total": sum(R["total"].values())})
        print(f"Q = {Q}: рейсов {c['routes']}, E[затраты рейсов] {c['expected']:.0f}, всего {rows_q[-1]['total']:.0f}")
    for B in args.capital:
        d = copy.deepcopy(base)
        d["replenishment"]["capital_limit"] = B
        d["methods"]["stage1"]["compare"] = [d["methods"]["stage1"]["method"]]
        d["methods"]["stage4"]["compare"] = []
        R = solve_all(d, quick=True)
        s3 = R["stage3"]
        rows_b.append({"capital": B, "lam": s3["lam"], "eoq_per_day": s3["per_day"], "active": s3["active"],
                       "total": sum(R["total"].values())})
        print(f"B = {B}: λ = {s3['lam']:.4f}, заказ и хранение {s3['per_day']:.0f} ₽/день, всего {rows_b[-1]['total']:.0f}")
    (out / "sensitivity.json").write_text(json.dumps(_jsonable({"capacity": rows_q, "capital": rows_b}),
                                                     ensure_ascii=False, indent=1), encoding="utf-8")
    save_fig(dplots.sensitivity_chart(rows_q, "capacity", "вместимость машины Q, посылок",
                                      [("expected", "E[затраты рейсов]"), ("worst", "худший сценарий")],
                                      "Чувствительность: вместимость машины"), out / "sens_capacity.png")
    save_fig(dplots.sensitivity_chart(rows_b, "capital", "лимит оборотного капитала B, ₽",
                                      [("eoq_per_day", "заказ и хранение, ₽/день")],
                                      "Чувствительность: лимит капитала"), out / "sens_capital.png")
    return 0


def cmd_verify(args):
    """Независимые проверки на данных задачи: полный перебор маршрутов для складов с
    числом ПВЗ <= 8, сравнение ЛП с linprog, партии — с общим решателем Лагранжа."""
    from optilab.delivery import vrp
    from optilab.methods.lagrange import solve_lagrange
    data = load(args.input)
    d = copy.deepcopy(data)
    d["methods"]["stage1"]["compare"] = [d["methods"]["stage1"]["method"]]
    d["methods"]["stage4"]["compare"] = []
    R = solve_all(d, quick=True)
    m, s3, s4 = R["model"], R["stage3"], R["stage4"]
    f = data["fleet"]
    ok = True
    print("Проверка 1. Маршруты: метаэвристика против полного перебора перестановок")
    for p in s4["chosen"]["plan"]:
        n = len(p["idx"])
        if n > 8:
            print(f"  склад {p['warehouse'] + 1}: {n} ПВЗ — перебор {n}! перестановок слишком долгий, пропуск")
            continue
        q = s4["q"][p["idx"]]
        ex, _, _ = vrp.solve(p["D"], q, f["capacity"], f["cost_per_km"], f["fixed_cost_per_route"], "exact")
        same = abs(ex.f - p["cost"]) < 1e-6
        ok &= same
        print(f"  склад {p['warehouse'] + 1}: {n} ПВЗ, перебор {ex.evaluations} перестановок: {ex.f:.2f} ₽, "
              f"метаэвристика: {p['cost']:.2f} ₽ — {'совпадает' if same else 'РАСХОДИТСЯ'}")
    print("Проверка 2. Транспортная задача: собственный симплекс-метод против scipy linprog")
    s2 = R["stage2"]
    same = s2["linprog"] is not None and abs(s2["linprog"] - s2["cost"]) < 1e-6
    ok &= same
    print(f"  симплекс {s2['cost']:.4f}, linprog {s2['linprog']:.4f} — {'совпадает' if same else 'РАСХОДИТСЯ'}")
    print("Проверка 3. Партии пополнения: формула Q(λ) + Ньютон против общего решателя Лагранжа (SymPy + Ньютон)")
    D, Kc, h, p, B = s3["D"], s3["K"], s3["h"], s3["p"], s3["B"]
    names = [f"Q{j + 1}" for j in range(len(D))]
    fstr = " + ".join(f"{Kc[j] * D[j]:.10g}/{names[j]} + {h / 2:.10g}*{names[j]}" for j in range(len(D)))
    gstr = " + ".join(f"{p / 2:.10g}*{v}" for v in names) + f" = {B:.10g}"
    lag = solve_lagrange(f"f({', '.join(names)}) = {fstr}", [gstr], n_starts=150, box=2 * float(s3["Q"].max()))
    pos = [c for c in lag.candidates if np.all(c.x > 0)]
    best = min(pos, key=lambda c: c.f)
    same = np.allclose(best.x, s3["Q"], rtol=1e-6)
    ok &= same
    print(f"  Q (формула) = {np.round(s3['Q'], 3).tolist()}, Q (решатель) = {np.round(best.x, 3).tolist()}, "
          f"λ = {s3['lam']:.6f} / {best.lam[0]:.6f}, характер: {best.nature} — {'совпадает' if same else 'РАСХОДИТСЯ'}")
    print("Все проверки пройдены" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


def cmd_params(args):
    """Влияние параметров отжига и муравьиного алгоритма (этап 4, самый большой склад)."""
    from optilab.delivery import vrp
    data = load(args.input)
    d = copy.deepcopy(data)
    d["methods"]["stage1"]["compare"] = [d["methods"]["stage1"]["method"]]
    d["methods"]["stage4"]["compare"] = []
    R = solve_all(d, quick=True)
    s4 = R["stage4"]
    p = max(s4["chosen"]["plan"], key=lambda p: len(p["idx"]))
    f = data["fleet"]
    q = s4["q"][p["idx"]]
    budget = data["methods"]["stage4"]["budget"]
    ex = vrp.solve(p["D"], q, f["capacity"], f["cost_per_km"], f["fixed_cost_per_route"], "sa", 60000, 99)[0].f
    grid = {"sa": [("p0", [0.3, 0.8, 0.95]), ("t_end_ratio", [1e-1, 1e-3, 1e-5])],
            "aco": [("beta", [0.0, 2.0, 5.0]), ("rho", [0.1, 0.3, 0.7]), ("alpha", [0.5, 1.0, 2.0])]}
    rows = []
    print(f"Склад {p['warehouse'] + 1}: {len(p['idx'])} ПВЗ, бюджет {budget}, {args.runs} запусков; "
          f"эталон (отжиг, бюджет 60 000): {ex:.2f} ₽")
    for meth, params in grid.items():
        for name, values in params:
            for v in values:
                cs = [vrp.solve(p["D"], q, f["capacity"], f["cost_per_km"], f["fixed_cost_per_route"], meth,
                                budget, s, **{name: v})[0].f for s in range(args.runs)]
                rows.append({"method": meth, "param": name, "value": v, "best": min(cs),
                             "median": float(np.median(cs)), "worst": max(cs),
                             "gap_median_%": 100 * (np.median(cs) - ex) / ex})
                print(f"  {meth:4s} {name:12s} = {v:<8g} лучший {min(cs):9.2f}  медиана {np.median(cs):9.2f}  "
                      f"худший {max(cs):9.2f}  отклонение медианы {rows[-1]['gap_median_%']:.2f}%")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "params.json").write_text(json.dumps(_jsonable({"reference": ex, "rows": rows}), ensure_ascii=False,
                                                indent=1), encoding="utf-8")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="OptiLab: оптимизация сети доставки")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("solve", help="решить задачу по входному файлу")
    p.add_argument("--input", default=str(ROOT.parent / "data" / "delivery.json"))
    p.add_argument("--output", default="results")
    p.add_argument("--set", action="append", help="изменить параметр: путь=значение (можно несколько)")
    p.add_argument("--quick", action="store_true", help="без сравнения методов (быстро)")
    p = sub.add_parser("sensitivity", help="анализ чувствительности")
    p.add_argument("--input", default=str(ROOT.parent / "data" / "delivery.json"))
    p.add_argument("--output", default="results")
    p.add_argument("--capacity", type=float, nargs="+", default=[80, 100, 120, 150, 200])
    p.add_argument("--capital", type=float, nargs="+", default=[500000, 700000, 900000, 1300000, 2000000])
    p = sub.add_parser("verify", help="независимые проверки решения")
    p.add_argument("--input", default=str(ROOT.parent / "data" / "delivery.json"))
    p = sub.add_parser("params", help="влияние параметров отжига и муравьиного алгоритма")
    p.add_argument("--input", default=str(ROOT.parent / "data" / "delivery.json"))
    p.add_argument("--output", default="results")
    p.add_argument("--runs", type=int, default=5)
    args = ap.parse_args(argv)
    try:
        return {"solve": cmd_solve, "sensitivity": cmd_sensitivity, "verify": cmd_verify,
                "params": cmd_params}[args.cmd](args)
    except InputError as exc:
        print(exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
