# Приложение OptiLab: оптимизация сети доставки
 
Приложение решает задачу из [docs/](../docs): размещение складов, подвоз из РЦ, партии
пополнения, рейсы с учётом случайного спроса и время выезда. Есть два интерфейса: **файловый**
(JSON на входе, `result.json` и `log.txt` на выходе) и **графический** (веб, Streamlit).
 
## Установка
 
Нужен Python 3.11–3.13. Команды выполняются из каталога `app/`.
 
```bash
python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# Linux / macOS:        source .venv/bin/activate
python -m pip install -r requirements.txt
```
 
Если виртуальное окружение уже создано в корне репозитория, достаточно активировать его и
выполнить `python -m pip install -r requirements.txt`. Вызов `python -m pip` надёжнее,
чем `pip`: он всегда использует интерпретатор активного окружения.
 
## Запуск
 
```bash
python src/cli.py solve --input data/delivery.json --output results/example            # полный расчёт (~2 мин)
python src/cli.py solve --input data/delivery.json --output results/quick --quick      # без сравнения методов (~15 с)
python src/cli.py solve --output results/q150 --set fleet.capacity=150 --set random.principle=guaranteed
python src/cli.py sensitivity --output results/example   # чувствительность к Q и лимиту капитала
python src/cli.py params --output results/params          # влияние параметров отжига и муравьиного алгоритма
python src/cli.py verify                                  # независимые проверки решения
python -m streamlit run src/app.py                        # веб-интерфейс (http://localhost:8501)
python -m pytest -q                                       # 106 тестов (~1–1,5 мин)
python src/lab.py all                                     # лаборатория методов, графики в lab_out/
```
 
Если `--input` не указан, используется `data/delivery.json`; если не указан `--output` —
каталог `results/`. В репозиторий сохраняется только эталонный расчёт `results/example/`
(полный режим, `seed = 42`); остальные каталоги результатов исключены через `.gitignore`.
 
Коды возврата `cli.py`: `0` — успех, `1` — проверка `verify` нашла расхождение,
`2` — ошибка во входных данных, `3` — транспортная задача несовместна.
 
## Выходные файлы
 
| Команда | Файл | Содержание |
|---|---|---|
| `solve` | `result.json` | значения переменных всех этапов, критерии, проверки ограничений (`constraints_satisfied`), сравнение методов и принципов, число итераций, время |
| `solve` | `log.txt` | журнал расчёта: исходные данные, решения, затраты, проверка каждого ограничения («да / НЕТ»), время этапов |
| `solve` | `summary.md` | журнал и графики одним файлом |
| `solve` | `map.png`, `stage1_methods.png`, `stage1_convergence.png`, `stage3_eoq.png`, `stage4_principles.png`, `stage4_routes.png`, `stage5_departure.png`, `cost_breakdown.png` | карта сети, сравнение методов, сходимость, партии, принципы, рейсы, время выезда, структура затрат |
| `solve` (без `--quick`) | `stage4_convergence.png` | сходимость методов этапа 4 |
| `sensitivity` | `sensitivity.json`, `sens_capacity.png`, `sens_capital.png` | затраты при разной вместимости машины и лимите капитала |
| `params` | `params.json` | результаты при разных параметрах отжига и муравьиного алгоритма |
| `verify` | — | только вывод в консоль; код возврата 0 или 1 |
| `lab.py` | `lab_out/*.png` | графики лаборатории методов |
 
## Формат входного файла
 
Пример — [`data/delivery.json`](data/delivery.json). Единицы: км, посылки в день, рубли, часы.
Все поля обязательны, кроме отмеченных «необязательно».
 
| Поле | Тип | Допустимые значения | Смысл |
|---|---|---|---|
| `name` | строка | необязательно | название задачи |
| `city.size_km` | число | > 0 | сторона квадрата города $L$ |
| `city.road_factor` | число | [1; 3] | коэффициент извилистости дорог $k$ |
| `customers[]` | список | ≥ 2 элементов | пункты выдачи (ПВЗ) |
| `customers[].id` | строка | уникальный; необязательно | имя ПВЗ |
| `customers[].x`, `.y` | число | [0; `size_km`] | координаты |
| `customers[].demand_min`, `demand_mean`, `demand_max` | число | 0 ≤ min ≤ mean ≤ max ≤ `fleet.capacity`, mean > 0 | спрос, посылок/день |
| `warehouses.count` | целое | [1; 10], не больше числа ПВЗ | число складов $m$ |
| `warehouses.rent_base`, `rent_center_extra` | число | ≥ 0 | аренда: база и надбавка в центре, ₽/день |
| `warehouses.rent_center` | [x, y] | — | центр «дорогой» зоны |
| `warehouses.rent_spread_km` | число | > 0 | ширина зоны дорогой аренды $\sigma$ |
| `warehouses.last_mile_cost_per_parcel_km` | число | ≥ 0 | $c_{lm}$ — оценка последней мили на этапе 1 |
| `warehouses.penalty` | число | ≥ 0 | штрафной коэффициент $M$ за запретные зоны |
| `warehouses.forbidden_zones[]` | список | x, y — числа; r > 0 | запретные круги (необязательно) |
| `sources[]` | список | ≥ 1; сумма `supply` ≥ сумма `demand_mean` | РЦ: `name`, `x`, `y`, `supply` > 0 |
| `inbound_cost_per_parcel_km` | число | ≥ 0 | тариф подвоза $c_{in}$ |
| `replenishment.horizon_days` | целое | [1; 365] | горизонт $N$ |
| `replenishment.order_cost`, `order_cost_per_km` | число | ≥ 0 | стоимость поставки $K_0$, $k_K$ |
| `replenishment.holding_cost_per_parcel_day` | число | > 0 | хранение $h_0$ |
| `replenishment.parcel_value` | число | > 0 | стоимость посылки $p$ |
| `replenishment.capital_limit` | число | > 0 | лимит капитала $B$ |
| `fleet.capacity` | число | > 0 | вместимость машины $Q_{\max}$ |
| `fleet.cost_per_km`, `fixed_cost_per_route`, `failure_penalty` | число | ≥ 0 | $c_{km}$, $F$, $P_{fail}$ |
| `fleet.speed_kmh` | число | > 0 | скорость $V$ |
| `fleet.service_min` | число | ≥ 0 | обслуживание одного ПВЗ, мин |
| `schedule.window` | [начало, конец] | 0 ≤ начало < конец ≤ 24 | окно выезда, ч |
| `schedule.open_hour`, `close_hour` | число | [0; 24] | открытие ПВЗ, закрытие склада |
| `schedule.driver_cost_per_hour`, `wait_cost_per_hour_stop`, `late_cost_per_hour` | число | ≥ 0 | $c_h$, $c_w$, $c_{late}$ |
| `schedule.traffic[]` | список | `peak` ∈ [0; 24], `width` > 0, `height` ≥ 0 | пики пробок |
| `random.demand_distribution` | строка | `triangular`, `uniform` | распределение спроса |
| `random.principle` | строка | `guaranteed`, `mean`, `expectation` | принцип учёта случайного спроса на этапе 4 |
| `random.alpha_grid` | список чисел | каждое из [0; 1] | запасы $\alpha$ для принципа мат. ожидания |
| `random.samples` | целое | [100; 200 000] | число сценариев $S$ |
| `methods.seed` | целое | ≥ 0 | зерно ГСЧ (воспроизводимость) |
| `methods.stage1.method` | строка | `gradient`, `nelder_mead`, `direct`, `genetic`, `evolution`, `de`, `annealing`, `tabu`, `pso`, `ants`, `bees`, `cuckoo` | основной метод этапа 1 |
| `methods.stage1.compare` | список строк | те же значения | методы для сравнения |
| `methods.stage1.budget`, `runs` | целое | [100; 10⁶], [1; 100] | бюджет вычислений, число запусков |
| `methods.stage4.method` | строка | `sa`, `aco`, `ga`, `tabu` | основной метод этапа 4 |
| `methods.stage4.compare`, `budget`, `runs` | — | как у этапа 1 | |
| `methods.stage5.eps` | число | > 0 | точность метода ломаных, ₽ |
 
Минимальный пример одного ПВЗ:
 
```json
{"id": "П01", "x": 4.56, "y": 6.55, "demand_mean": 25, "demand_min": 19, "demand_max": 31}
```
 
## Сообщения об ошибках
 
Программа проверяет файл целиком и выводит **все** ошибки сразу, с путём к полю. Код возврата — 2.
 
```
Ошибки во входных данных:
  - customers[3]: должно быть demand_min <= demand_mean <= demand_max (сейчас 99, 23, 29)
  - customers[7].demand_max: спрос 50 больше вместимости машины fleet.capacity = 30 — пункт нельзя обслужить одним рейсом
  - sources: суммарная мощность источников 360 меньше среднего спроса 612 — транспортная задача несовместна
  - fleet.speed_kmh: обязательное поле отсутствует
  - random.principle: допустимые значения ['guaranteed', 'mean', 'expectation'] (сейчас 'optimism')
```
 
Другие сообщения:
- `некорректный JSON (строка N, столбец M)` — синтаксическая ошибка;
- `ожидается число` — неверный тип;
- `должно быть >= / > / <=` — значение вне диапазона;
- `неизвестный метод` — опечатка в названии метода.
## Структура кода
 
```
src/
  cli.py                 файловый интерфейс: solve, sensitivity, verify, params
  app.py                 веб-интерфейс (раздел «Задача доставки» + лаборатория методов)
  lab.py                 отдельные методы курса на тестовых функциях
  optilab/
    core.py              Problem, Result, Tracker — единый интерфейс непрерывных методов
    methods/             реализации методов курса (без библиотечных оптимизаторов)
      __init__.py        реестр непрерывных методов METHODS и run(key, problem, max_evals, seed, **params)
      perm.py            метаэвристики на перестановках (отжиг, муравьи, ГА, запреты), реестр PERM_METHODS
      simplex.py lagrange.py piyavsky.py dp.py ...
    delivery/            модель задачи доставки
      data.py            чтение и проверка входного файла
      model.py           формулы (1)–(17) постановки
      vrp.py             split (схема Беллмана), решение CVRP, возвраты при перегрузе
      pipeline.py        пять этапов, журнал расчёта
      plots.py           графики
tests/                   pytest, 106 тестов: test_methods.py (50), test_exact.py (33), test_delivery.py (23)
data/                    delivery.json — пример; lagrange_variants.json — лабораторная работа
```
 
Все методы курса реализованы вручную. SciPy используется только для независимой проверки:
`linprog` — в журнале этапа 2 и в тестах, `minimize` — в тестах. SymPy применяется только
для символьного дифференцирования в общем решателе Лагранжа.
 