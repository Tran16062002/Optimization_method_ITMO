"""Веб-интерфейс OptiLab:  streamlit run app.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from optilab import expr as E  # noqa: E402
from optilab import plots  # noqa: E402
from optilab.benchmark import benchmark, ranking, summary  # noqa: E402
from optilab.functions import CATALOG, function_names, get_problem  # noqa: E402
from optilab.methods import METHODS, defaults, run  # noqa: E402
from optilab.methods.dp import all_optimal_plans, allocate_resource, brute_force  # noqa: E402
from optilab.methods.lagrange import solve_lagrange  # noqa: E402
from optilab.methods.piyavsky import golden_section, piyavsky  # noqa: E402
from optilab.methods.simplex import simplex  # noqa: E402
from optilab.methods.tsp import (TSP_METHODS, distance_matrix, held_karp,  # noqa: E402
                                 nearest_neighbor)

st.set_page_config(page_title="OptiLab — методы оптимизации", page_icon="📉", layout="wide")

GROUPS = {
    "Локальные и детерминированные": ["gradient", "nelder_mead", "direct"],
    "Эволюционные": ["genetic", "evolution", "de"],
    "Траекторные": ["annealing", "tabu"],
    "Роевые: частицы и муравьи": ["pso", "ants"],
    "Роевые: пчёлы и кукушки": ["bees", "cuckoo"],
}

PAGES = ["Задача доставки: решение", "О проекте", "Метод ломаных (1D)", "Многомерные методы",
         "Сравнение методов", "Коммивояжёр (муравьи, запреты, ГА, отжиг)", "Метод множителей Лагранжа",
         "ЛП: симплекс-метод", "Динамическое программирование"]
page = st.sidebar.radio("Раздел", PAGES)
if page != PAGES[0]:
    st.sidebar.caption("Разделы ниже первого — лаборатория отдельных методов курса.")
st.sidebar.caption("Все методы реализованы вручную на NumPy. Исходный код — папка optilab/methods.")


def show(fig):
    if fig is not None:
        st.pyplot(fig, clear_figure=True)
        plots.plt.close(fig)


def param_widgets(key, prefix):
    vals = {}
    for name, label, typ, default, lo, hi in METHODS[key]["params"]:
        k = f"{prefix}_{key}_{name}"
        if typ is bool:
            vals[name] = st.checkbox(label, value=default, key=k)
        elif typ == "choice":
            opts = list(lo.keys())
            vals[name] = st.selectbox(label, opts, index=opts.index(default),
                                      format_func=lambda o, d=lo: d[o], key=k)
        elif typ is int:
            vals[name] = int(st.number_input(label, int(lo), int(hi), int(default), key=k))
        else:
            vals[name] = float(st.number_input(label, float(lo), float(hi), float(default),
                                               format="%.6g", key=k))
    return vals


@st.cache_data(show_spinner=False)
def grid_cache(fkey, shift):
    return plots._grid2d(get_problem(fkey, 2, shift=shift))


# =================================================================== страницы

if page == "О проекте":
    st.title("OptiLab — лаборатория методов оптимизации")
    st.markdown("""
Проект по дисциплине **«Методы оптимизации»**. В одном приложении собраны методы курса,
реализованные с нуля, единый интерфейс для их сравнения и прикладная задача,
в которой каждый этап решается своим классом методов.

| Класс | Методы |
|---|---|
| Одномерные | метод ломаных (Пиявского), золотое сечение |
| Локальные | градиентный спуск (Армихо), Нелдер–Мид |
| Детерминированный глобальный | разбиение по осям (DIRECT) |
| Эволюционные | генетический алгоритм (отбор, **кроссовер**, **мутация** на выбор), эволюционная стратегия (μ,λ)/(μ+λ), дифференциальная эволюция |
| Траекторные | имитация отжига, поиск с запретами |
| Роевые | рой частиц, муравьиный алгоритм (ACO_R и для коммивояжёра), пчелиная колония (ABC), поиск кукушки |
| С ограничениями | метод множителей Лагранжа (с нерегулярными точками и окаймлённым гессианом) |
| Классические | двухфазный симплекс-метод, динамическое программирование (Беллман, Хелд–Карп) |

Все многомерные методы имеют одинаковую сигнатуру `method(problem, max_evals, seed, **params)`
и сравниваются при **одинаковом бюджете вычислений целевой функции**.
""")
    st.subheader("Прикладная задача «Сеть доставки „Последняя миля“»")
    st.markdown("""
1. **Где поставить 3 склада?** — непрерывная негладкая многоэкстремальная задача (6 переменных): все многомерные методы.
2. **Как объехать клиентов?** — задача коммивояжёра: муравьи, запреты, ГА, отжиг; эталон — ДП Хелда–Карпа.
3. **Когда выезжать?** — одномерная липшицевая функция с пробками: метод ломаных против золотого сечения.
4. **Как распределить курьеро-часы?** — метод Лагранжа (непрерывно) и ДП (целые часы).
""")

elif page == "Метод ломаных (1D)":
    st.title("Метод ломаных (метод Пиявского)")
    st.markdown(r"""
Для липшицевой $f$ на каждом отрезке между испытаниями строится «зуб» ломаной
$\varphi_i(x)=\max(f_i-L(x-x_i),\; f_{i+1}-L(x_{i+1}-x))$. Его нижняя вершина:
$x^*_i=\frac{x_i+x_{i+1}}2+\frac{f_i-f_{i+1}}{2L},\quad p^*_i=\frac{f_i+f_{i+1}}2-L\frac{x_{i+1}-x_i}2.$
Следующее испытание — в вершине с наименьшим $p^*$; остановка, когда $f_{best}-\min p^* \le \varepsilon$.
""")
    c1, c2 = st.columns([1, 2])
    with c1:
        s = st.text_input("f(x) =", "x + sin(3.14159*x)")
        presets = {"Своя функция": None,
                   "Растригин 1D": ("10 + x^2 - 10*cos(2*pi*x)", -4.0, 4.5),
                   "Экли 1D": ("-20*exp(-0.2*abs(x)) - exp(cos(2*pi*x)) + 20 + e", -4.0, 3.0),
                   "Швефель 1D": ("418.9829 - x*sin(sqrt(abs(x)))", -500.0, 500.0)}
        pre = st.selectbox("Или тестовая функция", list(presets))
        a = st.number_input("a", value=-5.0)
        b = st.number_input("b", value=5.0)
        if presets[pre]:
            s, a, b = presets[pre]
            st.code(f"f(x) = {s}, [{a}, {b}]")
        eps = st.number_input("Точность ε", value=0.01, min_value=1e-8, format="%.6g")
        mode = st.radio("Константа Липшица", ["Оценивать по испытаниям (L = r·max|Δf/Δx|)", "Задать вручную"])
        L = None
        r = 2.0
        if mode.startswith("Задать"):
            L = st.number_input("L", value=10.0, min_value=1e-9)
        else:
            r = st.slider("Коэффициент надёжности r", 1.1, 5.0, 2.0)
        maximize = st.checkbox("Искать максимум")
    try:
        e = E.parse(s)
        f = (lambda x: float(e(x)))
        res = piyavsky(f, a, b, eps=eps, L=L, r=r, maximize=maximize)
    except Exception as exc:  # показываем пользователю ошибку разбора
        st.error(f"Ошибка: {exc}")
        st.stop()
    with c2:
        m = st.columns(5)
        m[0].metric("x*", f"{res.x:.6f}")
        m[1].metric("f(x*)", f"{res.f:.6f}")
        m[2].metric("Итераций", res.nit)
        m[3].metric("L", f"{res.L:.4g}")
        m[4].metric("Время", f"{res.time * 1000:.2f} мс")
        st.caption(f"Нижняя оценка {'max' if maximize else 'min'}: {res.lower_bound:.6f}. {res.message}.")
        k = st.slider("Шаг построения ломаной", 0, len(res.snapshots) - 1, len(res.snapshots) - 1)
        fplot = (lambda x: f(x)) if not maximize else (lambda x: -f(x))
        snap = res.snapshots[k]
        if maximize:
            st.caption("При поиске максимума ломаная строится для −f(x).")
        show(plots.plot_piyavsky(res, fplot, a, b, snapshot=snap,
                                 title=f"Метод ломаных, шаг {k}: f(x) = {s}"))
    gx, gf, git, hist = golden_section(fplot, a, b, eps=1e-6)
    st.info(f"Для сравнения, золотое сечение (рассчитано на унимодальные функции): x = {gx:.6f}, "
            f"f = {(-gf if maximize else gf):.6f} за {git} итераций — на многоэкстремальной функции "
            "оно может остановиться в локальном экстремуме.")
    with st.expander("Таблица испытаний"):
        st.dataframe(pd.DataFrame({"№": range(1, len(res.order) + 1), "x": res.order,
                                   "f(x)": [f(x) for x in res.order]}), hide_index=True)

elif page == "Многомерные методы":
    st.title("Многомерная оптимизация: один метод крупным планом")
    names = function_names()
    c1, c2 = st.columns([1, 2])
    with c1:
        fkey = st.selectbox("Функция", list(names), index=2, format_func=lambda k: names[k])
        shift = st.checkbox("Сместить минимум от центра", value=True,
                            help="Иначе DIRECT находит минимум первым же вычислением в центре.")
        key = st.selectbox("Метод", list(METHODS), index=list(METHODS).index("pso"),
                           format_func=lambda k: METHODS[k]["name"])
        budget = st.number_input("Бюджет вычислений f", 50, 100000, 1500, step=100)
        seed = st.number_input("Зерно ГСЧ", 0, 10000, 1)
        with st.expander("Параметры метода", expanded=True):
            params = param_widgets(key, "one")
    prob = get_problem(fkey, 2, shift=shift)
    res = run(key, prob, max_evals=int(budget), seed=int(seed), **params)
    with c2:
        m = st.columns(4)
        m[0].metric("f найденное", f"{res.f:.4g}")
        m[1].metric("Ошибка f − f*", f"{res.f - (prob.f_opt or 0):.2e}")
        m[2].metric("Итераций", res.nit)
        m[3].metric("Время", f"{1000 * res.time:.0f} мс")
        st.caption(f"x = {np.array2string(res.x, precision=5)}; известный минимум "
                   f"x* = {np.array2string(prob.x_opt, precision=5)}")
        idx = None
        if len(res.snapshots) > 1:
            idx = st.slider("Итерация (снимок популяции/симплекса)", 0, len(res.snapshots) - 1,
                            len(res.snapshots) - 1)
        show(plots.plot_run_2d(prob, res, snapshot_index=idx, cache=grid_cache(fkey, shift)))
    show(plots.plot_convergence({METHODS[key]["name"]: res}, prob.f_opt, "Сходимость"))
    if res.extra:
        ex = {k: v for k, v in res.extra.items() if np.isscalar(v) or isinstance(v, dict)}
        if ex:
            st.json(ex)

elif page == "Сравнение методов":
    st.title("Сравнение методов при одинаковом бюджете")
    names = function_names()
    c = st.columns(4)
    fns = c[0].multiselect("Функции", list(names), default=["rosenbrock", "rastrigin", "ackley", "levy"],
                           format_func=lambda k: names[k])
    dim = c[1].selectbox("Размерность", [2, 5, 10, 20], index=0)
    budget = c[2].number_input("Бюджет f", 100, 200000, 3000, step=500)
    seeds = c[3].number_input("Запусков", 1, 50, 5)
    meths = st.multiselect("Методы", list(METHODS), default=list(METHODS),
                           format_func=lambda k: METHODS[k]["name"])
    if st.button("Запустить сравнение", type="primary"):
        bar = st.progress(0.0)
        df, curves, grid = benchmark(fns, meths, dim=dim, budget=int(budget), seeds=range(int(seeds)),
                                     progress=lambda p, s: bar.progress(p, text=s))
        bar.empty()
        st.session_state["bench"] = (df, curves, grid, fns, meths)
    if "bench" in st.session_state:
        df, curves, grid, fns_, meths_ = st.session_state["bench"]
        s = summary(df)
        st.subheader("Рейтинг (средний ранг медианной ошибки по функциям)")
        st.dataframe(ranking(df).rename(columns={"method": "Метод", "avg_rank": "Средний ранг",
                                                 "success": "Успехов, %", "time_ms": "Время, мс"}),
                     hide_index=True)
        show(plots.plot_heatmap(s))
        show(plots.plot_heatmap(s, "success", "Доля успешных запусков (ошибка ≤ 1e-4), %"))
        fsel = st.selectbox("Кривые сходимости для функции", fns_, format_func=lambda k: names[k])
        groups = {g: [k for k in ks if k in meths_] for g, ks in GROUPS.items()}
        groups = {g: ks for g, ks in groups.items() if ks}
        show(plots.plot_curves_grouped(curves, grid, fsel, groups, f"Сходимость: {names[fsel]}"))
        st.download_button("Скачать все запуски (CSV)", df.to_csv(index=False).encode("utf-8"),
                           "benchmark.csv", "text/csv")

elif page == "Коммивояжёр (муравьи, запреты, ГА, отжиг)":
    st.title("Задача коммивояжёра")
    c = st.columns(4)
    n = c[0].slider("Городов", 5, 60, 14)
    seed = c[1].number_input("Зерно карты", 0, 9999, 1)
    budget = c[2].number_input("Бюджет оценок маршрута", 1000, 500000, 20000, step=1000)
    rs = c[3].number_input("Зерно метода", 0, 9999, 0)
    with st.expander("Параметры"):
        cc = st.columns(4)
        alpha = cc[0].number_input("Муравьи: α", 0.0, 5.0, 1.0)
        beta = cc[0].number_input("Муравьи: β", 0.0, 10.0, 3.0)
        rho = cc[0].number_input("Муравьи: ρ (испарение)", 0.01, 1.0, 0.5)
        tenure = cc[1].number_input("Запреты: длина списка (0 = n/3)", 0, 200, 0)
        cx = cc[2].selectbox("ГА: кроссовер", ["ox", "pmx"], format_func=str.upper)
        mut = cc[2].selectbox("ГА: мутация", ["inversion", "swap", "insertion"],
                              format_func={"inversion": "Инверсия", "swap": "Обмен", "insertion": "Вставка"}.get)
        pm = cc[2].number_input("ГА: вероятность мутации", 0.0, 1.0, 0.3)
        p0 = cc[3].number_input("Отжиг: p0", 0.05, 0.99, 0.8)
    P = np.random.default_rng(int(seed)).random((n, 2)) * 100
    D = distance_matrix(P)
    from optilab.methods.tsp import annealing_tsp, ant_colony_tsp, genetic_tsp, tabu_tsp
    with st.spinner("Считаем..."):
        res = {"Муравьиный алгоритм": ant_colony_tsp(D, int(budget), int(rs), alpha=alpha, beta=beta, rho=rho),
               "Поиск с запретами": tabu_tsp(D, int(budget), int(rs), tenure=int(tenure) or None),
               "Генетический алгоритм": genetic_tsp(D, int(budget), int(rs), crossover=cx, mutation=mut, pm=pm),
               "Имитация отжига": annealing_tsp(D, int(budget), int(rs), p0=p0)}
        nn = nearest_neighbor(D)
        exact = held_karp(D) if n <= 15 else None
    rows = [{"Метод": "Ближайший сосед", "Длина": nn.length, "Время, мс": 1000 * nn.time}]
    rows += [{"Метод": k, "Длина": v.length, "Время, мс": 1000 * v.time} for k, v in res.items()]
    if exact:
        rows.append({"Метод": "Хелд–Карп (ДП, точно)", "Длина": exact.length, "Время, мс": 1000 * exact.time})
    st.dataframe(pd.DataFrame(rows).style.format({"Длина": "{:.2f}", "Время, мс": "{:.0f}"}), hide_index=True)
    if not exact:
        st.caption("Точный метод Хелда–Карпа (O(2ⁿn²)) запускается при n ≤ 15.")
    cols = st.columns(2)
    choice = cols[0].selectbox("Показать маршрут", list(res))
    with cols[0]:
        show(plots.plot_tour(P, res[choice].tour, f"{choice}: {res[choice].length:.2f}", labels=n <= 20))
    with cols[1]:
        show(plots.plot_pheromone(P, res["Муравьиный алгоритм"].extra["pheromone"], None))
    show(plots.plot_tsp_convergence(res, exact.length if exact else None))

elif page == "Метод множителей Лагранжа":
    st.title("Метод множителей Лагранжа")
    variants = json.load(open(ROOT.parent / "data" / "lagrange_variants.json", encoding="utf-8"))
    c1, c2 = st.columns([1, 2])
    with c1:
        src = st.radio("Задача", ["Вариант из методички", "Своя"])
        if src.startswith("Вариант"):
            n = st.selectbox("Вариант", [v["n"] for v in variants])
            v = variants[n - 1]
            f, g = v["f"], v["g"]
            st.code(f"{f}\n" + "\n".join(g))
        else:
            f = st.text_input("Целевая функция", "f(x, y) = x*y")
            g = [s for s in st.text_area("Ограничения-равенства (по одному в строке)",
                                         "x^2 + 4*y^2 = 8").splitlines() if s.strip()]
        starts = st.slider("Стартовых точек метода Ньютона", 20, 600, 200, 20)
    try:
        res = solve_lagrange(f, g, n_starts=starts)
    except Exception as exc:
        st.error(f"Ошибка: {exc}")
        st.stop()
    with c2:
        st.markdown("**1. Функция Лагранжа**")
        st.latex("L = " + res.L_latex)
        st.markdown("**2. Необходимые условия** (система решается методом Ньютона из многих стартов)")
        for eq in res.equations_latex:
            st.latex(eq)
        st.markdown("**3. Кандидаты и их характер**")
        tab = [{"Точка " + "(" + ", ".join(res.variables) + ")": c.pretty, "f": round(c.f, 8),
                "λ": "—" if c.lam is None else ", ".join(f"{x:.5g}" for x in c.lam),
                "Тип": c.kind, "Характер (2-й порядок)": c.nature, "Итог": c.label,
                "Собств. числа на касат. пр-ве": "" if c.eig is None else ", ".join(f"{x:.4g}" for x in c.eig),
                "Миноры окаймл. гессиана": ", ".join(f"{x:.4g}" for x in c.minors)}
               for c in res.candidates]
        st.dataframe(pd.DataFrame(tab), hide_index=True)
        if res.maximum and res.minimum:
            st.success(f"Наибольшее значение f = {res.maximum.f:.6g} в {res.maximum.pretty}; "
                       f"наименьшее f = {res.minimum.f:.6g} в {res.minimum.pretty}. "
                       "Это глобальные экстремумы, если множество ограничений замкнуто и ограничено.")
        st.caption("Для m ограничений и n переменных: локальный минимум, если последние n − m главных миноров "
                   "окаймлённой матрицы имеют знак (−1)^m; максимум — если знаки чередуются, начиная с (−1)^(m+1). "
                   "Равносильный критерий — знак собственных чисел гессиана L на касательном подпространстве.")
    show(plots.plot_lagrange_2d(res))

elif page == "ЛП: симплекс-метод":
    st.title("Двухфазный симплекс-метод")
    st.markdown("Ограничения — по одному в строке: коэффициенты, знак (`<=`, `>=`, `=`) и правая часть. "
                "Переменные неотрицательны.")
    c1, c2 = st.columns([1, 2])
    with c1:
        sense = st.radio("Цель", ["max", "min"], horizontal=True)
        c_txt = st.text_input("Коэффициенты целевой функции", "3 2 4")
        A_txt = st.text_area("Ограничения", "1 1 2 <= 4\n2 0 3 <= 5\n2 1 3 <= 7\n1 1 1 >= 1", height=150)
    try:
        c = np.array(c_txt.split(), float)
        A, S, b = [], [], []
        for line in A_txt.strip().splitlines():
            for op in ("<=", ">=", "="):
                if op in line:
                    lhs, rhs = line.split(op)
                    A.append([float(v) for v in lhs.split()])
                    S.append(op)
                    b.append(float(rhs))
                    break
        res = simplex(c, A, S, b, maximize=(sense == "max"))
    except Exception as exc:
        st.error(f"Ошибка ввода: {exc}")
        st.stop()
    with c2:
        if res.status == "optimal":
            st.success(f"Оптимальная точка: {np.round(res.x, 6).tolist()}, значение цели: {res.f:.6g} "
                       f"(итераций: {res.iterations})")
        else:
            st.warning(res.message)
        try:
            from scipy.optimize import linprog
            A_ub = [(-1 if s == ">=" else 1) * np.array(a) for a, s in zip(A, S) if s != "="]
            b_ub = [(-1 if s == ">=" else 1) * v for v, s in zip(b, S) if s != "="]
            A_eq = [a for a, s in zip(A, S) if s == "="]
            b_eq = [v for v, s in zip(b, S) if s == "="]
            ref = linprog(-c if sense == "max" else c, A_ub=A_ub or None, b_ub=b_ub or None,
                          A_eq=A_eq or None, b_eq=b_eq or None, method="highs")
            if ref.status == 0:
                st.caption(f"Проверка SciPy (HiGHS): {(-ref.fun if sense == 'max' else ref.fun):.6g}")
        except Exception:
            pass
    st.subheader("Симплекс-таблицы")
    for i, tb in enumerate(res.tableaux):
        T = tb["T"]
        names = tb["names"]
        rows = [names[j] if j is not None else "?" for j in tb["basis"]] + ["Δ"]
        df = pd.DataFrame(T, columns=names + ["b"], index=rows)
        cap = f"Фаза {tb['phase']}, таблица {i + 1}"
        if tb["enter"] is not None:
            cap += f": вводим {names[tb['enter']]}"
            if tb["leave"] is not None:
                cap += f", выводим {rows[tb['leave']]}"
        with st.expander(cap, expanded=(i == len(res.tableaux) - 1)):
            st.dataframe(df.style.format("{:.4g}"))

elif page == "Динамическое программирование":
    st.title("Динамическое программирование: распределение ресурса")
    st.markdown(r"$V_k(s)=\max_{0\le u\le s}\,[\,r_k(u)+V_{k+1}(s-u)\,]$, "
                r"$V_{n+1}(0)=0,\;V_{n+1}(s>0)=-\infty$ (весь ресурс распределяется).")
    R = st.number_input("Ресурс (целые единицы)", 1, 30, 4)
    nproj = st.number_input("Проектов", 1, 8, 3)
    base = [[0, 3, 5, 6, 7], [0, 2, 5, 7, 8], [0, 1, 4, 6, 9]]
    data = {f"Проект {k + 1}": [(base[k][u] if k < 3 and u < 5 else u * (k + 1)) for u in range(int(R) + 1)]
            for k in range(int(nproj))}
    df = st.data_editor(pd.DataFrame(data, index=pd.Index(range(int(R) + 1), name="Ресурс")))
    full = st.checkbox("Распределить весь ресурс", value=True)
    income = [df[c].astype(float).tolist() for c in df.columns]
    opt, plan, value, actions = allocate_resource(income, int(R), full=full)
    st.success(f"Максимальный доход: {opt:g}; оптимальные планы: {all_optimal_plans(actions, int(R))}")
    for k in range(len(income) - 1, -1, -1):
        st.markdown(f"**Этап {k + 1}**")
        st.dataframe(pd.DataFrame({"s": range(int(R) + 1),
                                   f"V_{k + 1}(s)": value[k],
                                   "Оптимальные u": [", ".join(map(str, a)) for a in actions[k]]}),
                     hide_index=True)
    if int(R) <= 12 and len(income) <= 6:
        bf, plans = brute_force(income, int(R), full)
        st.caption(f"Проверка полным перебором: {bf:g}, планы {plans}")

elif page == "Задача доставки: решение":
    import copy

    from optilab.delivery import plots as dplots
    from optilab.delivery.data import DEFAULT, PRINCIPLES, InputError, validate
    from optilab.delivery.pipeline import solve_all
    from optilab.methods.perm import PERM_METHODS

    st.title("Сеть доставки интернет-магазина: размещение, подвоз, запасы, рейсы, время выезда")
    up = st.sidebar.file_uploader("Входной файл JSON (формат — app/README.md)", type="json")
    try:
        base = json.loads(up.getvalue().decode("utf-8")) if up else json.loads(DEFAULT.read_text(encoding="utf-8"))
    except Exception as exc:
        st.error(f"Не удалось прочитать JSON: {exc}")
        st.stop()
    d = copy.deepcopy(base)
    with st.sidebar.expander("Параметры", expanded=True):
        d["warehouses"]["count"] = st.slider("Складов", 1, 5, int(d["warehouses"]["count"]))
        d["fleet"]["capacity"] = st.number_input("Вместимость машины Q, посылок", 10, 1000, int(d["fleet"]["capacity"]))
        d["replenishment"]["capital_limit"] = st.number_input("Лимит оборотного капитала B, ₽", 10000, 10 ** 8,
                                                              int(d["replenishment"]["capital_limit"]), step=50000)
        d["random"]["principle"] = st.selectbox("Принцип учёта случайного спроса", list(PRINCIPLES),
                                                index=list(PRINCIPLES).index(d["random"]["principle"]),
                                                format_func=PRINCIPLES.get)
        d["methods"]["stage1"]["method"] = st.selectbox("Метод этапа 1", list(METHODS),
                                                        index=list(METHODS).index(d["methods"]["stage1"]["method"]),
                                                        format_func=lambda k: METHODS[k]["name"])
        d["methods"]["stage4"]["method"] = st.selectbox("Метод этапа 4", list(PERM_METHODS),
                                                        index=list(PERM_METHODS).index(d["methods"]["stage4"]["method"]),
                                                        format_func=lambda k: PERM_METHODS[k][0])
        d["methods"]["seed"] = int(st.number_input("seed", 0, 10 ** 6, int(d["methods"]["seed"])))
        full = st.checkbox("Сравнить все методы (дольше, ~1,5 мин)", value=False)
    try:
        validate(d)
    except InputError as exc:
        st.error("Ошибки во входных данных:\n\n" + "\n".join(f"- {e}" for e in exc.errors))
        st.stop()

    @st.cache_resource(show_spinner="Решаем пять этапов...", max_entries=8)
    def _solve(js, full):
        return solve_all(json.loads(js), quick=not full)

    R = _solve(json.dumps(d, ensure_ascii=False), full)
    if not R["ok"]:
        st.error("Транспортная задача несовместна — см. журнал")
        st.code(R["log"].text())
        st.stop()
    m, s1, s2, s3, s4, s5 = (R["model"], R["stage1"], R["stage2"], R["stage3"], R["stage4"], R["stage5"])
    tot = sum(R["total"].values())
    c = st.columns(4)
    c[0].metric("Затраты сети, ₽/день", f"{tot:,.0f}".replace(",", " "))
    c[1].metric("Рейсов", s4["chosen"]["routes"])
    c[2].metric("P(возврата на склад)", f"{100 * s4['chosen']['p_any']:.1f}%")
    c[3].metric("Ограничения", "выполнены" if all(R["checks"].values()) else "НАРУШЕНЫ")
    tabs = st.tabs(["Карта", "1. Склады", "2. Подвоз (ЛП)", "3. Партии (Лагранж)", "4. Рейсы", "5. Время выезда",
                    "Журнал и файлы"])
    with tabs[0]:
        cc = st.columns([3, 2])
        with cc[0]:
            show(dplots.city_map(m, s1, s2, s4))
        with cc[1]:
            show(dplots.cost_breakdown(R["total"]))
    with tabs[1]:
        st.markdown("Негладкая многоэкстремальная функция F1 (6 переменных) — метаэвристики при одинаковом бюджете.")
        st.dataframe(pd.DataFrame([{"Метод": r["method"], "Лучший": r["best"], "Медиана": r["median"],
                                    "Худший": r["worst"], "Итераций": r["iterations"], "Время, мс": r["time_ms"]}
                                   for r in s1["rows"].values()]).style.format(precision=1), hide_index=True)
        show(dplots.stage1_methods(s1))
    with tabs[2]:
        X = s2["X"]
        st.dataframe(pd.DataFrame(X, index=[s["name"] for s in m.data["sources"]],
                                  columns=[f"Склад {j + 1}" for j in range(m.K)]).style.format("{:.1f}"))
        st.write(f"Затраты на подвоз: {s2['cost']:,.2f} ₽/день; итераций симплекс-метода: {s2['iterations']}; "
                 f"проверка linprog: {s2['linprog']:,.2f} ₽".replace(",", " "))
    with tabs[3]:
        st.latex(r"Q_j(\lambda)=\sqrt{\frac{2K_jD_j}{h+\lambda p}},\qquad p\sum_j Q_j/2 = B")
        st.write(f"λ* = {s3['lam']:.6g}; партии: {np.round(s3['Q'], 1).tolist()} (Уилсон: "
                 f"{np.round(s3['Q_wilson'], 1).tolist()})")
        show(dplots.eoq_chart(s3))
    with tabs[4]:
        show(dplots.principles_chart(s4))
        st.dataframe(pd.DataFrame([{"План по спросу": "q_max" if x["alpha"] == "max" else f"μ·(1+{x['alpha']})",
                                    "Рейсов": x["routes"], "км": x["km"], "Затраты плана": x["plan_cost"],
                                    "E[затраты]": x["expected"], "Худший сценарий": x["worst"],
                                    "P(возврата)": x["p_any"]} for x in s4["candidates"]]).style.format(
            {"км": "{:.1f}", "Затраты плана": "{:.0f}", "E[затраты]": "{:.0f}", "Худший сценарий": "{:.0f}",
             "P(возврата)": "{:.1%}"}), hide_index=True)
        show(dplots.routes_detail(m, s1, s4))
    with tabs[5]:
        r = st.selectbox("Рейс", range(len(s5)), format_func=lambda i: f"склад {s5[i]['warehouse'] + 1}, "
                                                                           f"рейс {s5[i]['route'] + 1}")
        show(dplots.departure(m, s5[r]))
    with tabs[6]:
        st.code(R["log"].text())
        from cli import result_json
        st.download_button("Скачать result.json", json.dumps(result_json(R), ensure_ascii=False, indent=1),
                           "result.json", "application/json")
        st.download_button("Скачать log.txt", R["log"].text(), "log.txt", "text/plain")
        st.download_button("Скачать входной файл с текущими параметрами", json.dumps(d, ensure_ascii=False, indent=1),
                           "delivery.json", "application/json")
