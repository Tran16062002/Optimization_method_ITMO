"""Конвейер решения задачи доставки: пять этапов, журнал расчёта и результаты.

Этап 1. Размещение складов            — метаэвристики (по умолчанию DE), сравнение 12 методов
Этап 2. Пополнение складов (ЛП)        — двухфазный симплекс-метод, проверка SciPy linprog
Этап 3. Размер партий пополнения        — множители Лагранжа (+ проверка методом ломаных)
Этап 4. Маршруты с грузоподъёмностью    — отжиг / муравьи / ГА / запреты + split (Беллман)
Этап 5. Время выезда                     — метод ломаных (+ золотое сечение для сравнения)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..methods import METHODS, run
from ..methods.perm import PERM_METHODS
from ..methods.piyavsky import golden_section, piyavsky
from ..methods.simplex import simplex
from . import vrp
from .data import PRINCIPLES
from .model import Model


@dataclass
class Log:
    lines: list[str] = field(default_factory=list)

    def __call__(self, s=""):
        self.lines.append(s)

    def text(self):
        return "\n".join(self.lines)


def _fmt(v, nd=2):
    return f"{v:,.{nd}f}".replace(",", " ")


# =================================================================== этап 1


def stage1(m: Model, log: Log, cfg: dict, seed: int):
    t0 = time.perf_counter()
    prob = m.stage1_problem()
    primary = cfg["method"]
    keys = list(dict.fromkeys([primary] + list(cfg.get("compare", []))))
    rows = {}
    for key in keys:
        res = [run(key, prob, max_evals=cfg["budget"], seed=seed + r) for r in range(cfg["runs"])]
        fs = np.array([r.f for r in res])
        rows[key] = {"method": METHODS[key]["name"], "best": float(fs.min()), "median": float(np.median(fs)),
                     "worst": float(fs.max()), "time_ms": 1000 * float(np.mean([r.time for r in res])),
                     "nfev": int(np.mean([r.nfev for r in res])), "iterations": int(np.mean([r.nit for r in res])),
                     "result": res[int(np.argmin(fs))], "runs": res}
    best = rows[primary]["result"]
    P = best.x.reshape(m.K, 2)
    lab, _ = m.assign(P)
    parts = m.stage1_parts(best.x)
    log("[Этап 1] Размещение складов: непрерывная негладкая многоэкстремальная задача, "
        f"переменных {2 * m.K}, бюджет {cfg['budget']} вычислений, запусков {cfg['runs']}")
    log(f"  Основной метод: {METHODS[primary]['name']}")
    for j, (x, y) in enumerate(P):
        log(f"  Склад {j + 1}: ({x:.3f}; {y:.3f}) км, ПВЗ: {int((lab == j).sum())}, "
            f"средний спрос {m.mu[lab == j].sum():.0f} посылок/день")
    log(f"  Критерий F1 = {_fmt(best.f)} ₽/день: последняя миля {_fmt(parts['last_mile'])} + аренда "
        f"{_fmt(parts['rent'])} + подвоз {_fmt(parts['inbound'])} + штраф {_fmt(parts['penalty'])}")
    zones_ok = m.zone_violation(P) < 1e-12
    inside = bool(np.all((P >= 0) & (P <= m.data["city"]["size_km"])))
    log(f"  Проверка ограничений: склады вне запретных зон — {'да' if zones_ok else 'НЕТ'}; "
        f"в границах города — {'да' if inside else 'НЕТ'}")
    log("  Сравнение методов (одинаковый бюджет):")
    for k, r in sorted(rows.items(), key=lambda kv: (kv[1]["median"], kv[1]["best"])):
        log(f"    {r['method']:34s} лучший {_fmt(r['best'])}  медиана {_fmt(r['median'])}  "
            f"худший {_fmt(r['worst'])}  итераций {r['iterations']}  {r['time_ms']:.0f} мс")
    log(f"  Время этапа: {time.perf_counter() - t0:.2f} с")
    return {"P": P, "labels": lab, "F": float(best.f), "parts": parts, "rows": rows, "best": best,
            "checks": {"zones": zones_ok, "inside_city": inside}}


# =================================================================== этап 2


def stage2(m: Model, log: Log, s1: dict):
    t0 = time.perf_counter()
    P, lab = s1["P"], s1["labels"]
    b = np.bincount(lab, weights=m.mu, minlength=m.K)       # E[спрос]: для линейной цели E[F]=F(E[ξ])
    b_max = np.bincount(lab, weights=m.qmax, minlength=m.K)
    cmat, c, A, senses, rhs = m.transport_lp(P, b)
    res = simplex(c, A, senses, rhs, maximize=False)
    log("[Этап 2] Пополнение складов из источников — транспортная задача ЛП, двухфазный симплекс-метод")
    log(f"  Спрос складов b (средний) = {np.round(b, 1).tolist()}; мощности источников a = {m.a.tolist()}")
    if b_max.sum() > m.a.sum():
        log(f"  Замечание: при гарантированном (максимальном) спросе {b_max.sum():.0f} > {m.a.sum():.0f} задача "
            "несовместна; используется среднее (для линейного критерия оно совпадает с мат. ожиданием)")
    out = {"b": b, "b_max": b_max, "cost_matrix": cmat, "status": res.status, "iterations": res.iterations,
           "tableaux": res.tableaux}
    if res.status != "optimal":
        log(f"  ОШИБКА: {res.message}")
        out["ok"] = False
        return out
    X = res.x.reshape(len(m.a), m.K)
    for s, src in enumerate(m.data["sources"]):
        log(f"  {src['name']}: " + ", ".join(f"склад {j + 1}: {X[s, j]:.1f}" for j in range(m.K))
            + f"  (всего {X[s].sum():.1f} из {m.a[s]:.0f})")
    log(f"  Затраты на подвоз: {_fmt(res.f)} ₽/день, итераций симплекс-метода: {res.iterations}")
    supply_ok = bool(np.all(X.sum(axis=1) <= m.a + 1e-7))
    demand_ok = bool(np.allclose(X.sum(axis=0), b, atol=1e-7))
    log(f"  Проверка ограничений: мощности (6) — {'да' if supply_ok else 'НЕТ'}; спрос (7) — "
        f"{'да' if demand_ok else 'НЕТ'}; x >= 0 (8) — {'да' if np.all(X >= -1e-9) else 'НЕТ'}")
    duals = res.duals if res.duals is not None else np.zeros(len(m.a))
    log("  Теневые цены мощностей источников (изменение затрат при +1 посылке мощности, ₽): "
        + ", ".join(f"{s['name']}: {d:+.3f}" for s, d in zip(m.data["sources"], duals)))
    check = None
    try:
        from scipy.optimize import linprog
        ub = [i for i, s in enumerate(senses) if s == "<="]
        eq = [i for i, s in enumerate(senses) if s == "="]
        ref = linprog(c, A_ub=A[ub], b_ub=rhs[ub], A_eq=A[eq], b_eq=rhs[eq], method="highs")
        check = float(ref.fun)
        log(f"  Независимая проверка (scipy linprog, HiGHS): {_fmt(check)} ₽/день — "
            f"{'совпадает' if abs(check - res.f) < 1e-6 * max(1, abs(check)) else 'РАСХОЖДЕНИЕ'}")
    except Exception:  # SciPy не обязателен для работы
        pass
    log(f"  Время этапа: {time.perf_counter() - t0:.2f} с")
    out.update({"X": X, "cost": float(res.f), "duals": duals, "ok": True, "linprog": check,
                "checks": {"supply": supply_ok, "demand": demand_ok}})
    return out


# =================================================================== этап 3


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


def stage3(m: Model, log: Log, s1: dict, s2: dict):
    t0 = time.perf_counter()
    r = m.data["replenishment"]
    N = r["horizon_days"]
    D, Kc, h, p, B = m.eoq_params(s1["P"], s2["X"])
    sol = eoq_lagrange(D, Kc, h, p, B)
    Q = sol["Q"]
    cost = eoq_cost(Q, D, Kc, h)
    cost_w = eoq_cost(sol["Q_wilson"], D, Kc, h)
    log(f"[Этап 3] Размер партий пополнения (модель Уилсона с лимитом оборотного капитала), горизонт {N} дней")
    log(f"  Спрос за горизонт D = {np.round(D).tolist()}, стоимость поставки K = {np.round(Kc).tolist()} ₽, "
        f"хранение h = {h:g} ₽/посылку за горизонт, стоимость посылки {p:g} ₽, лимит B = {_fmt(B, 0)} ₽")
    cap_w = p * sol["Q_wilson"].sum() / 2
    log(f"  Партии Уилсона без ограничения: {np.round(sol['Q_wilson'], 1).tolist()}, капитал в запасах "
        f"{_fmt(cap_w, 0)} ₽ — ограничение {'нарушено, оно активно' if sol['active'] else 'выполнено'}")
    if sol["active"]:
        log(f"  Множитель Лагранжа λ* = {sol['lam']:.6g} (итераций Ньютона: {len(sol['steps'])})")
    for j in range(m.K):
        log(f"  Склад {j + 1}: партия {Q[j]:.1f} посылок, поставок за горизонт {D[j] / Q[j]:.2f}, "
            f"интервал {N * Q[j] / D[j]:.2f} дня")
    used = p * Q.sum() / 2
    log(f"  Затраты на заказ и хранение: {_fmt(cost)} ₽ за {N} дней (без лимита было бы {_fmt(cost_w)} ₽); "
        f"капитал в запасах {_fmt(used, 0)} ₽ <= {_fmt(B, 0)} ₽ — {'да' if used <= B * (1 + 1e-9) else 'НЕТ'}")
    # независимая проверка: двойственная функция phi(lam) максимизируется методом ломаных
    pv = None
    if sol["active"]:
        Qf = (lambda lam: np.sqrt(2 * Kc * D / (h + lam * p)))
        phi = (lambda lam: eoq_cost(Qf(lam), D, Kc, h) + lam * (p * Qf(lam).sum() / 2 - B))
        hi = max(1e-9, 4 * sol["lam"])
        pv = piyavsky(phi, 0.0, hi, eps=1e-5 * abs(phi(sol["lam"])), maximize=True)
        log(f"  Проверка: максимум двойственной функции φ(λ) методом ломаных — λ = {pv.x:.6g}, "
            f"φ = {_fmt(pv.f)} (= прямая задача {_fmt(cost)}, разрыв двойственности "
            f"{abs(cost - pv.f) / cost:.1e}), испытаний {pv.nfev}")
    log(f"  Время этапа: {time.perf_counter() - t0:.2f} с")
    return {"D": D, "K": Kc, "h": h, "p": p, "B": B, "Q": Q, "Q_wilson": sol["Q_wilson"], "lam": sol["lam"],
            "active": sol["active"], "steps": sol["steps"], "cost": cost, "cost_wilson": cost_w,
            "capital_used": used, "piyavsky": pv, "per_day": cost / N}


# =================================================================== этап 4


def _plan(m, Dm, idx, q, method, budget, runs, seed):
    f = m.data["fleet"]
    best = None
    for r in range(runs):
        res, routes, km = vrp.solve(Dm, q[idx], f["capacity"], f["cost_per_km"], f["fixed_cost_per_route"],
                                    method, budget, seed + r)
        if best is None or res.cost < best[0].cost:
            best = (res, routes, km)
    return best


def stage4(m: Model, log: Log, s1: dict, cfg: dict, seed: int, quick: bool = False):
    t0 = time.perf_counter()
    f = m.data["fleet"]
    rnd = m.data["random"]
    rng = np.random.default_rng(seed)
    samples = m.sample_demand(rnd["samples"], rng)       # общие сценарии для всех планов
    principle = rnd["principle"]
    lab, P = s1["labels"], s1["P"]
    method, budget, runs = cfg["method"], cfg["budget"], cfg["runs"]
    log(f"[Этап 4] Маршруты с ограничением грузоподъёмности Q = {f['capacity']} посылок "
        f"(основной метод: {PERM_METHODS[method][0]}, бюджет {budget}, запусков {runs})")
    log(f"  Случайный спрос: {rnd['demand_distribution']}, сценариев {rnd['samples']}; "
        f"выбранный принцип: {PRINCIPLES[principle]}")
    alphas = sorted({float(a) for a in rnd["alpha_grid"]} | {0.0})
    candidates = []           # (alpha или 'max', план по всем складам)
    for a in alphas + ["max"]:
        q = m.qmax if a == "max" else m.demand("expectation", a)
        plan = []
        for j in range(m.K):
            idx = np.where(lab == j)[0]
            Dm = m.dist(np.vstack([P[j], m.C[idx]]), np.vstack([P[j], m.C[idx]]))
            res, routes, km = _plan(m, Dm, idx, q, method, budget, 1 if quick else runs, seed)
            extra, pfail, ex_s = vrp.recourse(routes, Dm, f["capacity"], samples[:, idx], f["cost_per_km"],
                                              f.get("failure_penalty", 0.0))
            plan.append({"warehouse": j, "idx": idx, "D": Dm, "res": res, "routes": routes, "km": km,
                         "cost": res.cost, "extra": extra, "pfail": pfail, "extra_s": ex_s})
        det = sum(p["cost"] for p in plan)
        ex_s = sum(p["extra_s"] for p in plan)
        candidates.append({"alpha": a, "plan": plan, "plan_cost": det, "expected": det + float(ex_s.mean()),
                           "worst": det + float(ex_s.max()), "p_any": float(np.mean(ex_s > 0)),
                           "routes": sum(len(p["routes"]) for p in plan), "km": sum(p["km"] for p in plan)})
    by = {str(c["alpha"]): c for c in candidates}
    best_exp = min(candidates, key=lambda c: c["expected"])
    chosen = {"guaranteed": by["max"], "mean": by["0.0"], "expectation": best_exp}[principle]
    log("  Сравнение принципов учёта случайного спроса:")
    log("    план по спросу          рейсов   км      затраты плана  E[затраты]   худший сценарий  P(возврат)")
    for c in candidates:
        name = "q_max (гарантир.)" if c["alpha"] == "max" else (
            "μ (среднее)" if c["alpha"] == 0 else f"μ·(1+{c['alpha']:.2f})")
        mark = " <- E[F] min" if c is best_exp else ""
        log(f"    {name:22s} {c['routes']:6d} {c['km']:7.1f}  {_fmt(c['plan_cost']):>13s}  {_fmt(c['expected']):>11s}  "
            f"{_fmt(c['worst']):>14s}  {c['p_any']:8.1%}{mark}")
    a_name = "q_max" if chosen["alpha"] == "max" else f"α = {chosen['alpha']}"
    log(f"  Выбран план: {a_name}; ожидаемые затраты {_fmt(chosen['expected'])} ₽/день")
    q_ch = m.qmax if chosen["alpha"] == "max" else m.demand("expectation", chosen["alpha"])
    for p in chosen["plan"]:
        for r_i, r in enumerate(p["routes"]):
            ids = [m.ids[p["idx"][i]] for i in r]
            load = q_ch[p["idx"][r]].sum()
            log(f"    Склад {p['warehouse'] + 1}, рейс {r_i + 1}: {' → '.join(['склад'] + ids + ['склад'])}; "
                f"{vrp.route_length(r, p['D']):.2f} км, загрузка {load:.0f}/{f['capacity']}")
    cap_ok = all(q_ch[p["idx"][r]].sum() <= f["capacity"] + 1e-9 for p in chosen["plan"] for r in p["routes"])
    once = sorted(int(p["idx"][i]) for p in chosen["plan"] for r in p["routes"] for i in r) == list(range(len(m.mu)))
    log(f"  Проверка ограничений: каждый ПВЗ ровно в одном рейсе (13) — {'да' if once else 'НЕТ'}; "
        f"загрузка <= Q (14) — {'да' if cap_ok else 'НЕТ'}")
    # сравнение методов при выбранном спросе
    comp = {}
    if not quick:
        log("  Сравнение методов при выбранном спросе (лучший/медиана из запусков, ₽/день):")
        for key in dict.fromkeys([method] + list(cfg.get("compare", []))):
            tot = np.zeros(runs)
            tm = 0.0
            for j in range(m.K):
                p = chosen["plan"][j]
                for r in range(runs):
                    res, _, _ = vrp.solve(p["D"], q_ch[p["idx"]], f["capacity"], f["cost_per_km"],
                                          f["fixed_cost_per_route"], key, budget, seed + r)
                    tot[r] += res.cost
                    tm += res.time
            comp[key] = {"method": PERM_METHODS[key][0], "best": float(tot.min()), "median": float(np.median(tot)),
                         "worst": float(tot.max()), "time_ms": 1000 * tm / runs}
            log(f"    {PERM_METHODS[key][0]:24s} лучший {_fmt(tot.min())}  медиана {_fmt(np.median(tot))}  "
                f"худший {_fmt(tot.max())}  {1000 * tm / runs:.0f} мс")
    log(f"  Время этапа: {time.perf_counter() - t0:.2f} с")
    return {"candidates": candidates, "chosen": chosen, "best_expected": best_exp, "principle": principle,
            "q": q_ch, "compare": comp, "checks": {"once": once, "capacity": cap_ok}}


# =================================================================== этап 5


def stage5(m: Model, log: Log, s4: dict, eps: float):
    t0 = time.perf_counter()
    a, b = m.data["schedule"]["window"]
    out = []
    log(f"[Этап 5] Время выезда каждого рейса t ∈ [{a}; {b}] ч — метод ломаных, ε = {eps} ₽")
    for p in s4["chosen"]["plan"]:
        for r_i, r in enumerate(p["routes"]):
            L = vrp.route_length(r, p["D"])
            fcost = (lambda t, L=L, s=len(r): m.departure_cost(L, s, t))
            pv = piyavsky(fcost, a, b, eps=eps)
            gx, gf, git, _ = golden_section(fcost, a, b, eps=1e-4)
            T = m.route_hours(L, len(r), pv.x)
            back = pv.x + T
            ok = back <= m.data["schedule"]["close_hour"] + 1e-9
            out.append({"warehouse": p["warehouse"], "route": r_i, "length": L, "stops": len(r), "f": fcost,
                        "piyavsky": pv, "golden": (gx, gf, git), "hours": T, "return": back, "ok": ok})
            hh = (lambda t: f"{int(t):02d}:{int(round(60 * (t % 1))) % 60:02d}")
            log(f"  Склад {p['warehouse'] + 1}, рейс {r_i + 1}: выезд {hh(pv.x)}, в пути {T:.2f} ч, возврат {hh(back)}, "
                f"затраты {_fmt(pv.f)} ₽; итераций {pv.nit}, L ≈ {pv.L:.0f}; золотое сечение: {hh(gx)} "
                f"({_fmt(gf)} ₽){'' if gf <= pv.f + eps else ' — локальный минимум'}; "
                f"возврат до закрытия — {'да' if ok else 'НЕТ'}")
    log(f"  Время этапа: {time.perf_counter() - t0:.2f} с")
    return out


# =================================================================== всё вместе


def solve_all(data: dict, quick: bool = False):
    t0 = time.perf_counter()
    m = Model(data)
    log = Log()
    cfg = data["methods"]
    seed = int(cfg["seed"])
    log(f"Задача: {data.get('name', 'доставка')}")
    log(f"ПВЗ: {len(m.mu)}, средний спрос {m.mu.sum():.0f} посылок/день (диапазон {m.qmin.sum():.0f}–{m.qmax.sum():.0f}), "
        f"складов: {m.K}, источников: {len(m.a)}, seed = {seed}")
    log("")
    c1 = dict(cfg["stage1"])
    if quick:
        c1.update(runs=1, compare=[c1["method"]])
    s1 = stage1(m, log, c1, seed)
    log("")
    s2 = stage2(m, log, s1)
    log("")
    if not s2["ok"]:
        return {"model": m, "log": log, "stage1": s1, "stage2": s2, "ok": False}
    s3 = stage3(m, log, s1, s2)
    log("")
    s4 = stage4(m, log, s1, cfg["stage4"], seed, quick)
    log("")
    s5 = stage5(m, log, s4, cfg.get("stage5", {}).get("eps", 1.0))
    log("")
    N = data["replenishment"]["horizon_days"]
    total = {"Аренда складов": s1["parts"]["rent"], "Подвоз из источников (ЛП)": s2["cost"],
             "Заказ и хранение запасов": s3["cost"] / N,
             "Рейсы: км и постоянные затраты (E)": s4["chosen"]["expected"],
             "Работа водителей по времени": sum(r["piyavsky"].f for r in s5)}
    log("Итог: затраты сети в день")
    for k, v in total.items():
        log(f"  {k:38s} {_fmt(v):>12s} ₽")
    log(f"  {'ВСЕГО':38s} {_fmt(sum(total.values())):>12s} ₽")
    checks = {**{f"1_{k}": v for k, v in s1["checks"].items()}, **{f"2_{k}": v for k, v in s2["checks"].items()},
              "3_capital": s3["capital_used"] <= s3["B"] * (1 + 1e-9),
              **{f"4_{k}": v for k, v in s4["checks"].items()}, "5_return": all(r["ok"] for r in s5)}
    log("Все ограничения выполнены" if all(checks.values()) else
        "ВНИМАНИЕ: нарушены ограничения: " + ", ".join(k for k, v in checks.items() if not v))
    log(f"Общее время расчёта: {time.perf_counter() - t0:.1f} с")
    return {"model": m, "log": log, "stage1": s1, "stage2": s2, "stage3": s3, "stage4": s4, "stage5": s5,
            "total": total, "checks": checks, "ok": True}
