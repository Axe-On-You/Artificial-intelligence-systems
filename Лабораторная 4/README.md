# Лабораторная работа № 4 — Decision Trees / Random Forest / Gradient Boosting

Системы искусственного интеллекта · Михайлов Петр Сергеевич, P3311

Преподаватель — Королёва Юлия Александровна.

Задача работы — реализовать деревья для классификации и регрессии, случайный лес и градиентный бустинг. На образцах белого вина сравниваются Gini и Entropy, изучаются глубина дерева, масштаб признаков, геометрия границ, число деревьев, важность признаков и Out-of-Bag. На данных о прочности бетона исследуются кривые RMSE, шаг бустинга и число слабых деревьев.

## Состав

| Файл | Назначение |
|---|---|
| [lab4.ipynb](lab4.ipynb) | Восемь экспериментов, оценка OOB и итоговые метрики |
| `models/tree.py` | Классификационное и регрессионное дерево с поиском порога |
| `models/forest.py`, `models/boosting.py` | Случайный лес и градиентный бустинг |
| `preprocessing.py`, `split.py`, `evaluation.py` | Чтение данных, разбиения и ручные метрики |
| `plots.py`, `docs/figures/`, `docs/results.json` | Построение графиков, иллюстрации и численные результаты |
| [Отчёт PDF](docs/lab4_report.pdf), [исходник TeX](docs/lab4_report.tex) | Методика, результаты и выводы |

## Запуск

В Git Bash из корня репозитория:

```bash
cd "Лабораторная 4"
py -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt
./.venv/Scripts/python.exe -m ipykernel install --sys-prefix --name python3 --display-name "Python 3"
./.venv/Scripts/python.exe -m notebook lab4.ipynb
```

В Jupyter выполнить **Restart Kernel and Run All Cells**. Для запуска из терминала:

```bash
./.venv/Scripts/python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 lab4.ipynb
```

В Linux или macOS для создания окружения используется `python3`, для его запуска — `.venv/bin/python`. Расчёты выполняются на CPU. Ноутбук читает локальные данные, сохраняет графики в `docs/figures/` и численные результаты в `docs/results.json`.

## Данные и оценка

- `data/winequality-white.csv` — 4 898 образцов белого вина, 11 физико-химических признаков, целевой класс `quality`. Источник — P. Cortez, A. Cerdeira, F. Almeida, T. Matos, J. Reis, [Wine Quality](https://doi.org/10.24432/C56S3T) (UCI, 2009, CC BY 4.0).
- `data/Concrete_Data.xls` — 1 030 записей, семь компонентов смеси, возраст в днях и измеренная прочность на сжатие в МПа. Источник — I.-C. Yeh, [Concrete Compressive Strength](https://doi.org/10.24432/C5PK67) (UCI, 1998, CC BY 4.0).

До разбиения удаляются точные повторы строк. Вино делится стратифицированно, бетон — по группам одинаковых входных признаков. Целевые доли train, validation и test — 60%, 20% и 20%. Для случайных операций используется `seed=1107`. Деревья используют пороги в исходных единицах признаков. Гиперпараметры выбираются по validation и фиксируются перед вычислением метрик на test.
