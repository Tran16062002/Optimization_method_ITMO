# Проектирование информационной системы OptiLab (ПроИС)

Курсовой проект по дисциплине «Проектирование информационных систем».
Тип системы — **решатель**: система оптимизации сети доставки интернет-магазина, задача
которой поставлена и решена в проекте по дисциплине «Методы оптимизации» (этапы а–ж,
[README репозитория](https://github.com/Tran16062002/Optimization_method_ITMO/blob/main/project/README.md)).

**Исполнитель:** Чан Тхи Лиен (K3340).

**Основной документ:** [design-document.md](design-document.md).

## Оглавление

| № | Раздел design-document.md | Диаграммы |
|---|---|---|
| 1 | [Замысел системы](design-document.md#1-замысел-системы) | — |
| 2 | [Заинтересованные стороны](design-document.md#2-заинтересованные-стороны) | — |
| 3 | [Требования (FR / NFR, приоритеты)](design-document.md#3-требования) | — |
| 4 | [Оптимизационная задача и схема решения](design-document.md#4-оптимизационная-задача-и-схема-решения) | рис. 1–2 (из [docs/diagrams/](../diagrams)) |
| 5 | [BPMN «как есть» и «как будет»](design-document.md#5-бизнес-процессы-bpmn-как-есть-и-как-будет) | рис. 3–4 |
| 6 | [Архитектура C4 (3 уровня)](design-document.md#6-архитектура-модель-c4) | рис. 5–7 |
| 7 | [UML: классы, развёртывание, последовательность, состояния](design-document.md#7-диаграммы-uml) | рис. 8–11 |
| 8 | [Данные и интерфейсы](design-document.md#8-данные-и-интерфейсы) | рис. 12–15 |
| 9 | [Качество и риски](design-document.md#9-качество-и-риски) | — |
| 10 | [План реализации](design-document.md#10-план-реализации) | — |
| 11 | [Матрица трассируемости](design-document.md#11-матрица-трассируемости) | — |
| 12 | [Глоссарий и источники](design-document.md#12-глоссарий-и-источники) | — |

## Ссылки на проект «Методы оптимизации»

- Репозиторий: [github_TranThiLien](https://github.com/Tran16062002/Optimization_method_ITMO/tree/main/project)
- Анализ задачи — [docs/01_analysis.md](https://github.com/Tran16062002/Optimization_method_ITMO/tree/main/project/docs/01_analysis.md)
- Математическая постановка — [docs/02_formulation.md](https://github.com/Tran16062002/Optimization_method_ITMO/tree/main/project/docs/02_formulation.md)
- Схема решения — [docs/03_solution_scheme.md](https://github.com/Tran16062002/Optimization_method_ITMO/tree/main/project/docs/03_solution_scheme.md)
- Алгоритмы по ГОСТ 19.701-90 — [docs/04_algorithm.md](https://github.com/Tran16062002/Optimization_method_ITMO/tree/main/project/docs/04_algorithm.md)
- Пример решения — [docs/05_example.md](https://github.com/Tran16062002/Optimization_method_ITMO/tree/main/project/docs/05_example.md)
- Реализация — [app/](https://github.com/Tran16062002/Optimization_method_ITMO/tree/main/project/app)

## Структура каталога

```
docs/design/
  README.md               этот файл
  design-document.md      проектная документация (12 разделов)
  design-document.pdf     та же документация в PDF (для печати)
  diagrams/
    src/                  исходники: *.puml (C4, UML, модель данных), *.bpmn (BPMN 2.0 XML), skin.iuml
    img/                  PNG (и SVG для BPMN), вставлены в документ
    tools/                bpmn_specs.py + bpmn_gen.py — генерация .bpmn; render_bpmn.js — рендер в SVG/PNG
  img/                    макеты экранов (снимки веб-интерфейса)
```

## Как пересобрать диаграммы

```bash
# C4 и UML (PlantUML ≥ 1.2023, библиотека C4 входит в стандартную поставку)
cd docs/design/diagrams/src
java -jar plantuml.jar -tpng -o ../img *.puml

# BPMN: описание → .bpmn → изображение
cd ../tools
python bpmn_specs.py                      # пишет ../src/bpmn_asis.bpmn, ../src/bpmn_tobe.bpmn
npm install bpmn-js playwright && npx playwright install chromium
node render_bpmn.js ../src/bpmn_asis.bpmn ../img/bpmn_asis.svg ../img/bpmn_asis.png
node render_bpmn.js ../src/bpmn_tobe.bpmn ../img/bpmn_tobe.svg ../img/bpmn_tobe.png
```

Файлы `.bpmn` открываются в Camunda Modeler и на https://demo.bpmn.io.

## История версий

## История версий

| Версия | Дата | Изменения |
|---|---|---|
| 0.1 | 01.12.2026 | Этап 1 (а): анализ текстовой формулировки задачи |
| 0.2 | 01.12.2026 | библиотека методов оптимизации из лабораторных работ, тесты методов, игнорирование служебных файлов |
| 0.3 | 01.12.2026 | Этапы 2–4 (б–г): математическая постановка, схема решения, схемы алгоритмов по ГОСТ 19.701-90 |
| 0.4 | 01.12.2026 | Этап 5 (д): модель задачи доставки, рейсы, конвейер решения и CLI, тесты модели, веб-интерфейс и документация приложения |
| 0.5 | 02.12.2026 | Этап 6: результаты расчёта примера (seed = 42) |
| 0.6 | 02.12.2026 | Этапы 7–8 (е–ж): пример решения, заключение |
| 1.0 | 02.12.2026 | исправления — версия для сдачи «Методов оптимизации» |
| 1.1 | 05.12.2026 | проектная документация «Проектирование ИС» ([docs/design/](docs/design)) и исправления всех |
