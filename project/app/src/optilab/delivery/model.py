"""Математическая модель задачи доставки (обозначения — как в docs/02_formulation.md).

Номера формул (1), (2), ... в комментариях совпадают с номерами в постановке —
по ним строится матрица прослеживаемости «ограничение в тексте — формула — код».
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core import Problem


@dataclass
class Model:
    data: dict
    C: np.ndarray = field(init=False)      # координаты ПВЗ, км
    mu: np.ndarray = field(init=False)     # средний спрос, посылок/день
    qmin: np.ndarray = field(init=False)
    qmax: np.ndarray = field(init=False)
    S: np.ndarray = field(init=False)      # координаты источников
    a: np.ndarray = field(init=False)      # мощность источников, посылок/день

    def __post_init__(self):
        cs = self.data["customers"]
        self.ids = [c.get("id", str(i)) for i, c in enumerate(cs)]
        self.C = np.array([[c["x"], c["y"]] for c in cs], float)
        self.mu = np.array([c["demand_mean"] for c in cs], float)
        self.qmin = np.array([c["demand_min"] for c in cs], float)
        self.qmax = np.array([c["demand_max"] for c in cs], float)
        self.S = np.array([[s["x"], s["y"]] for s in self.data["sources"]], float)
        self.a = np.array([s["supply"] for s in self.data["sources"]], float)

    # ----------------------------------------------------------------- общее
    @property
    def K(self) -> int:
        return int(self.data["warehouses"]["count"])

    @property
    def k_road(self) -> float:
        return float(self.data["city"]["road_factor"])

    def dist(self, A, B):
        """Дорожное расстояние: евклидово × коэффициент извилистости дорог."""
        A, B = np.atleast_2d(A), np.atleast_2d(B)
        return self.k_road * np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))

    def demand(self, principle: str, alpha: float = 0.0) -> np.ndarray:
        """Планируемый спрос по выбранному принципу учёта случайности:
        guaranteed -> q_max (худший случай), mean -> mu, expectation -> mu (1 + alpha)."""
        if principle == "guaranteed":
            return self.qmax.copy()
        if principle == "mean":
            return self.mu.copy()
        return np.minimum(self.mu * (1 + alpha), self.qmax)

    def sample_demand(self, n: int, rng) -> np.ndarray:
        """Выборка спроса (n × N): треугольное распределение (min, mean, max) или равномерное."""
        kind = self.data["random"]["demand_distribution"]
        lo, hi = self.qmin, self.qmax
        if kind == "uniform":
            return lo + rng.random((n, lo.size)) * (hi - lo)
        mode = np.clip(self.mu, lo, hi)
        same = hi <= lo
        hi2 = np.where(same, lo + 1e-9, hi)
        return np.where(same, lo, rng.triangular(lo, np.minimum(mode, hi2), hi2, size=(n, lo.size)))

    # ----------------------------------------------------------- этап 1: склады
    def rent(self, P):
        w = self.data["warehouses"]
        d2 = np.sum((np.atleast_2d(P) - w["rent_center"]) ** 2, axis=-1)
        return w["rent_base"] + w["rent_center_extra"] * np.exp(-d2 / (2 * w["rent_spread_km"] ** 2))

    def zone_violation(self, P):
        """Сумма квадратов глубины захода складов в запретные зоны (формула (4))."""
        v = 0.0
        for z in self.data["warehouses"].get("forbidden_zones", []):
            d = np.linalg.norm(np.atleast_2d(P) - [z["x"], z["y"]], axis=1)
            v += float(np.sum(np.maximum(0.0, z["r"] - d) ** 2))
        return v

    def assign(self, P):
        """Закрепление ПВЗ за ближайшим складом (формула (3)): номер склада и расстояние."""
        D = self.dist(self.C, P)
        return np.argmin(D, axis=1), D.min(axis=1)

    def stage1_parts(self, x):
        P = np.asarray(x, float).reshape(self.K, 2)
        lab, dmin = self.assign(P)
        w = self.data["warehouses"]
        last_mile = w["last_mile_cost_per_parcel_km"] * float(self.mu @ dmin)          # (1a)
        rent = float(np.sum(self.rent(P)))                                              # (1b)
        b = np.bincount(lab, weights=self.mu, minlength=self.K)
        inbound = self.data["inbound_cost_per_parcel_km"] * float(
            b @ self.dist(P, self.S).min(axis=1))                                       # (1c)
        penalty = w["penalty"] * self.zone_violation(P)                                 # (4)
        return {"last_mile": last_mile, "rent": rent, "inbound": inbound, "penalty": penalty}

    def stage1_objective(self, x) -> float:
        return sum(self.stage1_parts(x).values())

    def stage1_problem(self) -> Problem:
        L = float(self.data["city"]["size_km"])
        return Problem(f=self.stage1_objective, bounds=np.tile([0.0, L], (2 * self.K, 1)),
                       name=f"Размещение {self.K} складов")

    # ------------------------------------------------- этап 2: транспортная задача
    def transport_lp(self, P, b):
        """min sum c_sj x_sj; sum_j x_sj <= a_s (6); sum_s x_sj = b_j (7); x >= 0 (8)."""
        m, K = len(self.a), len(P)
        cmat = self.data["inbound_cost_per_parcel_km"] * self.dist(self.S, P)   # (5)
        c = cmat.ravel()
        A, senses, rhs = [], [], []
        for s in range(m):
            row = np.zeros(m * K)
            row[s * K:(s + 1) * K] = 1
            A.append(row), senses.append("<="), rhs.append(self.a[s])
        for j in range(K):
            row = np.zeros(m * K)
            row[j::K] = 1
            A.append(row), senses.append("="), rhs.append(b[j])
        return cmat, c, np.array(A), senses, np.array(rhs)

    # --------------------------------------------------- этап 3: пополнение складов
    def eoq_params(self, P, X):
        """D_j — спрос за горизонт, K_j — стоимость одной поставки на склад j
        (постоянная часть + средневзвешенное расстояние от источников по плану X)."""
        r = self.data["replenishment"]
        N = r["horizon_days"]
        b = X.sum(axis=0)
        D = N * b
        dist = self.dist(self.S, P)
        avg = np.where(b > 0, (X * dist).sum(axis=0) / np.maximum(b, 1e-12), dist.min(axis=0))
        Kc = r["order_cost"] + r["order_cost_per_km"] * avg
        h = r["holding_cost_per_parcel_day"] * N    # хранение одной посылки за горизонт
        return D, Kc, h, float(r["parcel_value"]), float(r["capital_limit"])

    # -------------------------------------------------------- этап 4: маршруты (CVRP)
    def route_cost(self, length_km, n_routes):
        f = self.data["fleet"]
        return f["cost_per_km"] * length_km + f["fixed_cost_per_route"] * n_routes

    # ------------------------------------------------------- этап 5: время выезда
    def traffic(self, t):
        m = 1.0
        for p in self.data["schedule"]["traffic"]:
            m = m + p["height"] * np.exp(-((t - p["peak"]) ** 2) / (2 * p["width"] ** 2))
        return m

    def route_hours(self, length_km, stops, t):
        f = self.data["fleet"]
        return length_km / f["speed_kmh"] * self.traffic(t) + stops * f["service_min"] / 60

    def departure_cost(self, length_km, stops, t):
        """Оплата водителя + ожидание открытия ПВЗ + штраф за возвращение после закрытия (16)."""
        s = self.data["schedule"]
        T = self.route_hours(length_km, stops, t)
        wait = s["wait_cost_per_hour_stop"] * stops * max(0.0, s["open_hour"] - t)
        late = s["late_cost_per_hour"] * max(0.0, t + T - s["close_hour"])
        return s["driver_cost_per_hour"] * T + wait + late
