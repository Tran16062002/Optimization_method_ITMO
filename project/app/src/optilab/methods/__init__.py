"""Реестр методов многомерной оптимизации (единый интерфейс method(problem, max_evals, seed, **params)).

Для каждого метода описаны параметры — по ним строится форма в веб-интерфейсе.
Формат параметра: (имя, подпись, тип, значение по умолчанию, min, max | список вариантов).
"""
from __future__ import annotations

from .annealing import simulated_annealing
from .ant import ant_colony_continuous
from .bees import bee_colony
from .cuckoo import cuckoo_search
from .direct import direct
from .evolution import differential_evolution, evolution_strategy
from .genetic import genetic
from .gradient import gradient_descent
from .nelder_mead import nelder_mead
from .operators import CROSSOVER_NAMES, MUTATION_NAMES, SELECTION_NAMES
from .swarm import particle_swarm
from .tabu import tabu_search

METHODS = {
    "gradient": {
        "name": "Градиентный спуск (Армихо)", "func": gradient_descent, "group": "Локальные",
        "params": [("step0", "Начальный шаг (доля ширины)", float, 0.1, 0.001, 1.0),
                   ("multistart", "Мультистарт", bool, True, None, None)]},
    "nelder_mead": {
        "name": "Нелдер–Мид", "func": nelder_mead, "group": "Локальные",
        "params": [("alpha", "Отражение α", float, 1.0, 0.1, 3.0),
                   ("gamma", "Растяжение γ", float, 2.0, 1.1, 5.0),
                   ("rho", "Сжатие ρ", float, 0.5, 0.05, 0.95),
                   ("sigma", "Редукция σ", float, 0.5, 0.05, 0.95),
                   ("init_step", "Размер начального симплекса", float, 0.1, 0.001, 1.0)]},
    "direct": {
        "name": "Разбиение по осям (DIRECT)", "func": direct, "group": "Детерминированные глобальные",
        "params": [("eps", "ε (баланс локального и глобального поиска)", float, 1e-4, 0.0, 0.1)]},
    "genetic": {
        "name": "Генетический алгоритм", "func": genetic, "group": "Эволюционные",
        "params": [("pop_size", "Размер популяции", int, 50, 10, 300),
                   ("selection", "Отбор", "choice", "tournament", SELECTION_NAMES, None),
                   ("crossover", "Кроссовер", "choice", "blx", CROSSOVER_NAMES, None),
                   ("mutation", "Мутация", "choice", "gauss", MUTATION_NAMES, None),
                   ("pc", "Вероятность кроссовера", float, 0.9, 0.0, 1.0),
                   ("sigma", "σ мутации (доля ширины)", float, 0.1, 0.001, 0.5),
                   ("elite", "Элитизм (особей)", int, 2, 0, 10)]},
    "evolution": {
        "name": "Эволюционная стратегия (μ,λ)", "func": evolution_strategy, "group": "Эволюционные",
        "params": [("mu", "μ (родители)", int, 10, 2, 50),
                   ("lam", "λ (потомки)", int, 70, 5, 300),
                   ("plus", "Отбор (μ+λ)", bool, False, None, None),
                   ("sigma0", "Начальный шаг σ0", float, 0.2, 0.001, 0.5)]},
    "de": {
        "name": "Дифференциальная эволюция", "func": differential_evolution, "group": "Эволюционные",
        "params": [("pop_size", "Размер популяции", int, 20, 5, 200),
                   ("F", "Масштаб F", float, 0.7, 0.1, 2.0),
                   ("CR", "Вероятность кроссовера CR", float, 0.9, 0.0, 1.0)]},
    "annealing": {
        "name": "Имитация отжига", "func": simulated_annealing, "group": "Траекторные",
        "params": [("p0", "Начальная вероятность принять ухудшение", float, 0.8, 0.05, 0.99),
                   ("t_end_ratio", "T_конечная / T0", float, 1e-4, 1e-8, 0.5),
                   ("step", "Начальный шаг (доля ширины)", float, 0.1, 0.001, 0.5)]},
    "tabu": {
        "name": "Поиск с запретами", "func": tabu_search, "group": "Траекторные",
        "params": [("n_neighbors", "Соседей на итерации", int, 12, 2, 60),
                   ("tenure", "Длина списка запретов", int, 10, 1, 100),
                   ("radius", "Радиус окрестности (доля ширины)", float, 0.1, 0.001, 0.5),
                   ("tabu_radius", "Радиус запрета (доля радиуса окрестности)", float, 0.3, 0.0, 1.0)]},
    "pso": {
        "name": "Рой частиц (PSO)", "func": particle_swarm, "group": "Роевые",
        "params": [("swarm_size", "Частиц", int, 30, 5, 200),
                   ("w_start", "Инерция w (начало)", float, 0.729, 0.0, 1.2),
                   ("w_end", "Инерция w (конец)", float, 0.729, 0.0, 1.2),
                   ("c1", "Когнитивный c1", float, 1.49445, 0.0, 4.0),
                   ("c2", "Социальный c2", float, 1.49445, 0.0, 4.0),
                   ("topology", "Топология", "choice", "global",
                    {"global": "Глобальная", "ring": "Кольцо"}, None)]},
    "ants": {
        "name": "Муравьиный алгоритм (ACO_R)", "func": ant_colony_continuous, "group": "Роевые",
        "params": [("archive", "Размер архива k", int, 30, 5, 200),
                   ("ants", "Муравьёв на итерации", int, 10, 1, 100),
                   ("q", "q (давление отбора)", float, 0.2, 0.01, 1.0),
                   ("xi", "ξ (испарение)", float, 0.85, 0.05, 2.0)]},
    "bees": {
        "name": "Пчелиная колония (ABC)", "func": bee_colony, "group": "Роевые",
        "params": [("n_sources", "Источников нектара", int, 20, 4, 200),
                   ("limit", "Лимит без улучшений (0 = SN·n)", int, 0, 0, 1000)]},
    "cuckoo": {
        "name": "Поиск кукушки", "func": cuckoo_search, "group": "Роевые",
        "params": [("n_nests", "Гнёзд", int, 25, 5, 200),
                   ("pa", "Доля обнаруженных яиц pa", float, 0.25, 0.0, 1.0),
                   ("alpha", "Масштаб шага Леви α", float, 0.01, 1e-4, 1.0),
                   ("beta", "Показатель Леви β", float, 1.5, 1.01, 1.99)]},
}


def run(key: str, problem, max_evals: int = 3000, seed=None, **params):
    spec = METHODS[key]
    p = {k: v for k, v in params.items() if v is not None}
    if key == "bees" and not p.get("limit"):
        p.pop("limit", None)
    return spec["func"](problem, max_evals=max_evals, seed=seed, **p)


def defaults(key: str) -> dict:
    return {p[0]: p[3] for p in METHODS[key]["params"]}
