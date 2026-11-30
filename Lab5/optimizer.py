"""
Гибридный метод оптимизации: ACO_R (муравьиный алгоритм с архивом решений) → Нелдер–Мид,
вариант № 8, схема «последовательная» (relay) с перезапусками.
Автор: <Чан Тхи Лиен>, группа <K3340>.

Обязательный интерфейс (не менять):
    optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params) -> dict

Возвращаемый словарь:
    x         — np.ndarray shape (2,) — найденная точка (обязательно)
    f         — float — значение f(x) (обязательно)
    nfe       — int — число вычислений f (обязательно)
    history   — list[float] — лучшее значение после каждого вычисления f (для графика сходимости)
    switches  — list[(int, str)] — моменты переключения методов: (nfe, "название этапа")
    snapshots — list[(int, str, np.ndarray)] — положения популяции/роя: (nfe, подпись, точки (n, 2))
    minima    — list[(np.ndarray, float)] — различные минимумы, найденные в циклах (дополнительно)

Идея:
  цикл = ACO_R (глобально: архив из k решений задаёт смесь гауссовых ядер, муравьи берут из неё
         новые точки) → Нелдер–Мид из лучшего решения архива (локально, до сходимости симплекса).
  Переход ACO_R → NM: архив «схлопнулся» (разброс < aco_tol от размера области), лучшее не
  улучшалось aco_stall итераций или исчерпана доля бюджета цикла (1 − local_share).
  Если после NM бюджета осталось не меньше min_cycle, начинается новый цикл со свежим архивом —
  так метод находит другие ямы (у Химмельблау их четыре) и страхуется от неверной ямы.
  Если patience циклов подряд не улучшили лучшее значение, новые циклы не запускаются: метод
  экономит время. Остаток идёт на повторный NM из лучшей точки с маленьким симплексом.

Правила:
  * никакой печати и рисования внутри optimize (это искажает время);
  * все случайные числа — только из rng = np.random.default_rng(seed);
  * не превышать max_nfe: на битве лишнее вычисление прерывает запуск (запуск — неуспешный);
  * параметры метода задаются значениями по умолчанию ниже и на защите не меняются.
"""
from __future__ import annotations

import numpy as np

# ------------------------------------------------------------- параметры метода
DEFAULTS = dict(
    archive_size=30,      # k — размер архива ACO_R
    ants=10,              # m — муравьёв (новых точек) за итерацию
    q=0.2,                # «локальность» выбора направляющего решения (меньше — элитарнее)
    xi=0.85,              # ξ — аналог испарения: масштаб ширины гауссовых ядер
    aco_tol=1e-4,         # архив считается сошедшимся, если его разброс < aco_tol · (b − a)
    aco_stall=40,         # итераций ACO_R без улучшения лучшего → переход к NM
    local_share=0.2,      # доля бюджета цикла, которая гарантированно остаётся для NM
    nm_xtol=1e-9,         # останов NM: диаметр симплекса < nm_xtol · (b − a)
    nm_ftol=1e-15,        # останов NM: разброс значений в вершинах < nm_ftol · (1 + |f|)
    min_cycle=1500,       # минимальный остаток бюджета для нового цикла ACO_R → NM
    patience=10,          # стоп, если столько циклов подряд не улучшили лучшее значение
    use_aco=True,         # False — вместо ACO_R одна случайная точка (мультистарт NM, для сравнения)
)


class Budget:
    """Учёт вычислений, лучшей точки и истории. Используйте self.eval вместо f."""

    def __init__(self, f, bounds, max_nfe, constraints=None, penalty=1e6):
        self.f, self.max_nfe = f, max_nfe
        self.lo = np.array([b[0] for b in bounds], dtype=float)
        self.hi = np.array([b[1] for b in bounds], dtype=float)
        self.constraints = list(constraints or [])
        self.penalty = penalty
        self.nfe = 0
        self.best_x, self.best_f = None, np.inf
        self.history, self.switches, self.snapshots = [], [], []

    @property
    def left(self) -> int:
        return self.max_nfe - self.nfe

    def clip(self, x):
        return np.clip(x, self.lo, self.hi)

    def violation(self, x):
        return sum(max(0.0, g(x)) for g in self.constraints)

    def eval(self, x) -> float:
        """Значение со штрафом за нарушение ограничений; inf, если бюджет исчерпан."""
        if self.nfe >= self.max_nfe:
            return np.inf
        x = self.clip(np.asarray(x, dtype=float))
        self.nfe += 1
        fx = float(self.f(x))
        v = self.violation(x)
        val = fx + self.penalty * v
        if v == 0 and fx < self.best_f:
            self.best_f, self.best_x = fx, x.copy()
        self.history.append(self.best_f)
        return val

    def stage(self, name):
        self.switches.append((self.nfe, name))

    def snap(self, name, points):
        self.snapshots.append((self.nfe, name, np.array(points, dtype=float).copy()))

    def result(self):
        x = self.best_x if self.best_x is not None else (self.lo + self.hi) / 2
        return {"x": x, "f": self.best_f, "nfe": self.nfe, "history": self.history,
                "switches": self.switches, "snapshots": self.snapshots}


def reflect(x, lo, hi):
    """Отражение от границ прямоугольника (с последующей проекцией на случай дальнего вылета)."""
    x = np.where(x < lo, 2 * lo - x, x)
    x = np.where(x > hi, 2 * hi - x, x)
    return np.clip(x, lo, hi)


# ------------------------------------------------------------- компонент 1: ACO_R
def aco_stage(B: Budget, rng, budget, archive_size, ants, q, xi, aco_tol, aco_stall,
              label="ACO_R", show=False, **_):
    """ACO_R (Socha, Dorigo, 2008). Архив S из k лучших решений, отсортированных по f.
    Вес решения ранга l: w_l ∝ exp(−l² / (2 q² k²)). Муравей выбирает направляющее решение l
    с вероятностью p_l = w_l / Σw и по каждой координате берёт точку из N(s_l, σ_l),
    σ_l = ξ · Σ_e |s_e − s_l| / (k − 1). Новые точки сливаются с архивом, худшие отбрасываются
    (это и есть «испарение феромона»). Возвращает архив (точки, значения)."""
    if label:
        B.stage(label)
    stop = B.nfe + budget
    span = B.hi - B.lo
    k = archive_size

    S = rng.uniform(B.lo, B.hi, size=(k, 2))
    F = np.array([B.eval(x) for x in S[: max(0, min(k, stop - B.nfe))]])
    S = S[: len(F)]
    if len(F) == 0:
        return S, F
    order = np.argsort(F)
    S, F = S[order], F[order]
    if show:
        B.snap("ACO_R: старт", S)

    rank = np.arange(len(F))
    w = np.exp(-rank**2 / (2 * (q * k) ** 2))
    p = w / w.sum()

    best, stall, it, mid_done = F[0], 0, 0, False
    while B.nfe < stop:
        n = min(ants, stop - B.nfe)
        g = rng.choice(len(F), size=n, p=p)                       # направляющие решения
        sigma = xi * np.abs(S[None, :, :] - S[g][:, None, :]).sum(axis=1) / max(1, len(F) - 1)
        X = reflect(S[g] + sigma * rng.standard_normal((n, 2)), B.lo, B.hi)
        FX = np.array([B.eval(x) for x in X])

        S, F = np.vstack([S, X]), np.concatenate([F, FX])
        order = np.argsort(F, kind="stable")[:k]
        S, F = S[order], F[order]
        it += 1

        if F[0] < best - 1e-12 * (1 + abs(best)):
            best, stall = F[0], 0
        else:
            stall += 1
        if show and not mid_done and it == 30:
            B.snap(f"ACO_R: итерация {it}", S)
            mid_done = True
        spread = np.max((S.max(axis=0) - S.min(axis=0)) / span)
        if spread < aco_tol or stall >= aco_stall:
            break
    if show:
        B.snap("ACO_R → NM", S)
    return S, F


# ------------------------------------------------------------- компонент 2: Нелдер–Мид
def nm_stage(B: Budget, x0, f0, step, budget, nm_xtol, nm_ftol, label="NM", **_):
    """Симплексный метод Нелдера–Мида (α = 1, γ = 2, ρ = 0.5, σ = 0.5).
    Начальный симплекс: x0, x0 + step_1·e1, x0 + step_2·e2 (сдвиг внутрь области).
    Вершины проецируются на прямоугольник. Останов: сошёлся симплекс или кончился бюджет."""
    if label:
        B.stage(label)
    stop = B.nfe + budget
    span = B.hi - B.lo
    x0 = B.clip(np.asarray(x0, dtype=float))
    P = [x0]
    for d in range(2):
        e = np.zeros(2)
        e[d] = step[d] if x0[d] + step[d] <= B.hi[d] else -step[d]
        P.append(B.clip(x0 + e))
    P = np.array(P)
    V = np.array([f0] + [B.eval(x) for x in P[1:]])

    def ev(x):
        x = B.clip(x)
        return x, B.eval(x)

    while B.nfe < stop:
        o = np.argsort(V)
        P, V = P[o], V[o]
        diam = np.max(np.abs(P[1:] - P[0]) / span)
        if diam < nm_xtol or (V[-1] - V[0]) <= nm_ftol * (1 + abs(V[0])):
            break
        c = P[:2].mean(axis=0)                                   # центр тяжести без худшей
        xr, fr = ev(c + (c - P[2]))                              # отражение
        if fr < V[0]:
            if B.nfe >= stop:
                P[2], V[2] = xr, fr
                break
            xe, fe = ev(c + 2 * (c - P[2]))                      # растяжение
            P[2], V[2] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < V[1]:
            P[2], V[2] = xr, fr
        else:
            if B.nfe >= stop:
                break
            if fr < V[2]:                                        # внешнее сжатие
                xc, fc = ev(c + 0.5 * (xr - c))
                ok = fc <= fr
            else:                                                # внутреннее сжатие
                xc, fc = ev(c + 0.5 * (P[2] - c))
                ok = fc < V[2]
            if ok:
                P[2], V[2] = xc, fc
            else:                                                # редукция к лучшей вершине
                for i in (1, 2):
                    if B.nfe >= stop:
                        break
                    P[i], V[i] = ev(P[0] + 0.5 * (P[i] - P[0]))
    i = int(np.argmin(V))
    return P[i], V[i]


# ------------------------------------------------------------- точка входа
def optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    p = {**DEFAULTS, **params}
    rng = np.random.default_rng(seed)
    B = Budget(f, bounds, max_nfe, constraints)
    span = B.hi - B.lo
    minima = []

    def remember(x, fx):
        if np.isfinite(fx) and all(np.max(np.abs(x - m) / span) > 1e-3 for m, _ in minima):
            minima.append((np.array(x, dtype=float), float(fx)))

    def progress(best, idle):
        """Цикл полезен, если лучшее значение заметно уменьшилось."""
        if not np.isfinite(best) or B.best_f < best - 1e-10 * (1 + abs(best)):
            return B.best_f, 0
        return best, idle + 1

    cycle, idle, best = 0, 0, np.inf
    while B.left > 0:
        cycle += 1
        if cycle > 1 and (B.left < p["min_cycle"] or idle >= p["patience"]):
            break
        if cycle > 1:                                            # одна отметка на цикл
            B.stage(f"перезапуск {cycle}")
        first = cycle == 1
        if not p["use_aco"]:                                     # мультистарт NM (сравнение)
            x = rng.uniform(B.lo, B.hi)
            if first:
                B.stage("случайная точка")
            S, F = np.vstack([x, x - 0.1 * span, x + 0.1 * span]), np.array([B.eval(x)])
        else:
            n_aco = B.left - int(B.left * p["local_share"])
            S, F = aco_stage(B, rng, n_aco, label="ACO_R" if first else None, show=first, **p)
        if p["local_share"] <= 0 or B.left == 0 or len(F) == 0:
            best, idle = progress(best, idle)                    # «только ACO_R»: перезапуски
            continue
        step = np.clip(S.max(axis=0) - S.min(axis=0), 1e-6 * span, 0.1 * span)
        x, fx = nm_stage(B, S[0], F[0], step, B.left, label="NM" if first else None, **p)
        remember(x, fx)
        best, idle = progress(best, idle)

    # остаток бюджета: повторный NM из лучшей точки с маленьким симплексом (проверка сходимости)
    if p["local_share"] > 0 and B.left > 3 and B.best_x is not None:
        x, fx = nm_stage(B, B.best_x, B.best_f, 1e-4 * span, B.left, label="NM: уточнение", **p)
        remember(x, fx)

    res = B.result()
    res["minima"] = sorted(minima, key=lambda t: t[1])
    return res