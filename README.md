# Сверхпроводники

## Электро-потребление — решение хакатона

## Установка

Требуется Python 3.10 или новее. Из корня этой папки создайте виртуальное окружение:

```bash
python -m venv .venv
```

Windows:

```bat
.venv\Scripts\python -m pip install -r requirements.txt
```

Linux/macOS:

```bash
.venv/bin/python -m pip install -r requirements.txt
```

## Данные и запуск

Распакуйте выданные организаторами входные CSV-файлы в локальную папку `dataset/` под именами `nodes.csv` и `lines.csv`. В таблицах нужны исходные признаки узлов и линий; целевые столбцы для запуска не требуются.

Windows:

```bat
.venv\Scripts\python baseline_solution.py --nodes dataset\nodes.csv --lines dataset\lines.csv --out-dir predictions
```

Linux/macOS:

```bash
.venv/bin/python baseline_solution.py --nodes dataset/nodes.csv --lines dataset/lines.csv --out-dir predictions
```

Используются готовые numpy-веса `models/weights_final_numpy.joblib`. Скрипт создаёт `predictions/` при необходимости и записывает `predictions/pred_nodes.csv` и `predictions/pred_lines.csv`.

## Состав

`baseline_solution.py` — запуск прогноза; `src/final.py` — модель и инференс; `models/weights_final_numpy.joblib` — веса модели. Для инференса нужны только numpy, pandas и joblib; sklearn и torch не требуются.
