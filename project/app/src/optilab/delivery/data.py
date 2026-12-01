"""Загрузка и проверка входного файла задачи доставки (JSON).

Формат описан в app/README.md. Все ошибки собираются и выводятся сразу, с путём к полю:
    customers[3].demand_max: должно быть >= demand_mean (сейчас 10 < 12)
"""
from __future__ import annotations

import json
from pathlib import Path

from ..methods import METHODS
from ..methods.perm import PERM_METHODS

DEFAULT = Path(__file__).resolve().parents[3] / "data" / "delivery.json"
PRINCIPLES = {"guaranteed": "гарантированный результат (минимакс)",
              "mean": "среднее значение",
              "expectation": "математическое ожидание критерия"}


class InputError(ValueError):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("Ошибки во входных данных:\n  - " + "\n  - ".join(errors))


def load(path: str | Path | None = None) -> dict:
    p = Path(path or DEFAULT)
    if not p.exists():
        raise InputError([f"Файл не найден: {p}"])
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise InputError([f"{p.name}: некорректный JSON (строка {exc.lineno}, столбец {exc.colno}): {exc.msg}"]) from None
    validate(data)
    return data


def _num(errors, obj, key, path, lo=None, hi=None, integer=False, strict_lo=False):
    if not isinstance(obj, dict) or key not in obj:
        errors.append(f"{path}.{key}: обязательное поле отсутствует")
        return None
    v = obj[key]
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        errors.append(f"{path}.{key}: ожидается число, получено {type(v).__name__} ({v!r})")
        return None
    if integer and int(v) != v:
        errors.append(f"{path}.{key}: ожидается целое число (сейчас {v})")
    if lo is not None and (v <= lo if strict_lo else v < lo):
        errors.append(f"{path}.{key}: должно быть {'>' if strict_lo else '>='} {lo} (сейчас {v})")
    if hi is not None and v > hi:
        errors.append(f"{path}.{key}: должно быть <= {hi} (сейчас {v})")
    return v


def _sec(errors, data, key):
    v = data.get(key)
    if not isinstance(v, dict):
        errors.append(f"{key}: обязательный раздел отсутствует или не является объектом")
        return {}
    return v


def validate(d: dict) -> None:
    e: list[str] = []
    if not isinstance(d, dict):
        raise InputError(["Корень файла должен быть объектом JSON"])
    city = _sec(e, d, "city")
    size = _num(e, city, "size_km", "city", 0, strict_lo=True) or 1
    _num(e, city, "road_factor", "city", 1.0, 3.0)

    cs = d.get("customers")
    if not isinstance(cs, list) or len(cs) < 2:
        e.append("customers: нужен список минимум из 2 пунктов выдачи")
        cs = []
    ids = set()
    for i, c in enumerate(cs):
        p = f"customers[{i}]"
        if not isinstance(c, dict):
            e.append(f"{p}: ожидается объект")
            continue
        cid = c.get("id", str(i))
        if cid in ids:
            e.append(f"{p}.id: повторяющийся идентификатор {cid!r}")
        ids.add(cid)
        _num(e, c, "x", p, 0, size)
        _num(e, c, "y", p, 0, size)
        lo = _num(e, c, "demand_min", p, 0)
        m = _num(e, c, "demand_mean", p, 0, strict_lo=True)
        hi = _num(e, c, "demand_max", p, 0)
        if None not in (lo, m, hi) and not lo <= m <= hi:
            e.append(f"{p}: должно быть demand_min <= demand_mean <= demand_max (сейчас {lo}, {m}, {hi})")

    w = _sec(e, d, "warehouses")
    K = _num(e, w, "count", "warehouses", 1, 10, integer=True)
    if K is not None and cs and K > len(cs):
        e.append(f"warehouses.count: складов ({K}) больше, чем пунктов выдачи ({len(cs)})")
    for k in ("rent_base", "rent_center_extra", "last_mile_cost_per_parcel_km", "penalty"):
        _num(e, w, k, "warehouses", 0)
    _num(e, w, "rent_spread_km", "warehouses", 0, strict_lo=True)
    if not (isinstance(w.get("rent_center"), list) and len(w.get("rent_center", [])) == 2):
        e.append("warehouses.rent_center: ожидается [x, y]")
    for i, z in enumerate(w.get("forbidden_zones", [])):
        for k in ("x", "y"):
            _num(e, z, k, f"warehouses.forbidden_zones[{i}]")
        _num(e, z, "r", f"warehouses.forbidden_zones[{i}]", 0, strict_lo=True)

    src = d.get("sources")
    if not isinstance(src, list) or not src:
        e.append("sources: нужен непустой список источников пополнения")
        src = []
    for i, s in enumerate(src):
        for k in ("x", "y"):
            _num(e, s, k, f"sources[{i}]")
        _num(e, s, "supply", f"sources[{i}]", 0, strict_lo=True)
    _num(e, d, "inbound_cost_per_parcel_km", "<корень>", 0)
    if cs and src and all(isinstance(c, dict) for c in cs):
        try:
            tot = sum(float(c["demand_mean"]) for c in cs)
            sup = sum(float(s["supply"]) for s in src)
            if sup < tot:
                e.append(f"sources: суммарная мощность источников {sup:g} меньше среднего спроса {tot:g} — "
                         "транспортная задача несовместна")
        except (KeyError, TypeError, ValueError):
            pass

    r = _sec(e, d, "replenishment")
    _num(e, r, "horizon_days", "replenishment", 1, 365, integer=True)
    for k in ("order_cost", "order_cost_per_km"):
        _num(e, r, k, "replenishment", 0)
    for k in ("holding_cost_per_parcel_day", "parcel_value", "capital_limit"):
        _num(e, r, k, "replenishment", 0, strict_lo=True)

    f = _sec(e, d, "fleet")
    Q = _num(e, f, "capacity", "fleet", 0, strict_lo=True)
    for k in ("cost_per_km", "fixed_cost_per_route", "service_min", "failure_penalty"):
        _num(e, f, k, "fleet", 0)
    _num(e, f, "speed_kmh", "fleet", 0, strict_lo=True)
    if Q is not None:
        for i, c in enumerate(cs):
            if isinstance(c, dict) and isinstance(c.get("demand_max"), (int, float)) and c["demand_max"] > Q:
                e.append(f"customers[{i}].demand_max: спрос {c['demand_max']} больше вместимости машины "
                         f"fleet.capacity = {Q} — пункт нельзя обслужить одним рейсом")

    s = _sec(e, d, "schedule")
    win = s.get("window")
    if not (isinstance(win, list) and len(win) == 2 and all(isinstance(v, (int, float)) for v in win)
            and 0 <= win[0] < win[1] <= 24):
        e.append("schedule.window: ожидается [начало, конец] в часах, 0 <= начало < конец <= 24")
    for k in ("open_hour", "close_hour"):
        _num(e, s, k, "schedule", 0, 24)
    for k in ("driver_cost_per_hour", "wait_cost_per_hour_stop", "late_cost_per_hour"):
        _num(e, s, k, "schedule", 0)
    for i, t in enumerate(s.get("traffic", [])):
        _num(e, t, "peak", f"schedule.traffic[{i}]", 0, 24)
        _num(e, t, "width", f"schedule.traffic[{i}]", 0, strict_lo=True)
        _num(e, t, "height", f"schedule.traffic[{i}]", 0)

    rd = _sec(e, d, "random")
    if rd.get("principle") not in PRINCIPLES:
        e.append(f"random.principle: допустимые значения {list(PRINCIPLES)} (сейчас {rd.get('principle')!r})")
    if rd.get("demand_distribution") not in ("triangular", "uniform"):
        e.append("random.demand_distribution: допустимые значения ['triangular', 'uniform']")
    _num(e, rd, "samples", "random", 100, 200000, integer=True)
    ag = rd.get("alpha_grid")
    if not (isinstance(ag, list) and ag and all(isinstance(a, (int, float)) and 0 <= a <= 1 for a in ag)):
        e.append("random.alpha_grid: ожидается непустой список чисел из [0, 1]")

    m = _sec(e, d, "methods")
    _num(e, m, "seed", "methods", 0, integer=True)
    s1 = m.get("stage1", {})
    if s1.get("method") not in METHODS:
        e.append(f"methods.stage1.method: допустимые значения {list(METHODS)}")
    for k in s1.get("compare", []):
        if k not in METHODS:
            e.append(f"methods.stage1.compare: неизвестный метод {k!r}")
    _num(e, s1, "budget", "methods.stage1", 100, 10 ** 6, integer=True)
    _num(e, s1, "runs", "methods.stage1", 1, 100, integer=True)
    s4 = m.get("stage4", {})
    if s4.get("method") not in PERM_METHODS:
        e.append(f"methods.stage4.method: допустимые значения {list(PERM_METHODS)}")
    for k in s4.get("compare", []):
        if k not in PERM_METHODS:
            e.append(f"methods.stage4.compare: неизвестный метод {k!r}")
    _num(e, s4, "budget", "methods.stage4", 100, 10 ** 6, integer=True)
    _num(e, s4, "runs", "methods.stage4", 1, 100, integer=True)
    _num(e, m.get("stage5", {}), "eps", "methods.stage5", 0, strict_lo=True)
    if e:
        raise InputError(e)
