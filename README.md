# Сверхпроводники

## Электро-потребление — решение хакатона

Название команды: **Сверхпроводники**.

## Установка зависимостей

Требуется Python 3.10 или новее. Все зависимости, необходимые для обучения и инференса, перечислены в `requirements.txt`. Из корня репозитория создайте окружение и установите их:

```bash
python -m venv .venv
```

Windows:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Linux/macOS:

```bash
.venv/bin/python -m pip install -r requirements.txt
```

Если нужен только инференс готовой модели, можно установить облегчённый набор: `requirements-inference.txt`.

## Данные

Распакуйте CSV-файлы в локальную папку `dataset/` в корне репозитория. Для обучения скрипт ожидает `dataset/train_nodes.csv` и `dataset/train_lines.csv` с размеченными опытами. Для получения прогноза нужны `dataset/nodes.csv` и `dataset/lines.csv`. CSV-файлы должны быть в UTF-8.

Для обучения обязательны столбцы узлов `ID_опыта`, `Номер`, `U_ном`, `P_н`, `Q_н`, `P_г`, `V`, `Delta`, `regime_valid`; столбцы линий `ID_опыта`, `Номер`, `N_s`, `N_e`, `type`, `R`, `X`, `B`, `Kt`, `I_max`, `I_доп`, `I_zarg`. Для инференса обязательны входные узловые столбцы `ID_опыта`, `Номер`, `U_ном`, `P_н`, `P_г` и входные столбцы линий `ID_опыта`, `Номер`, `N_s`, `N_e`, `type`, `R`, `X`, `B`, `Kt`. Целевые столбцы для прогноза не нужны.

Для готовых весов ожидается полная сеть: узлы 1–34 и 999, линии 1–80. В каждом опыте строки узлов и линий должны относиться к одному и тому же ID_опыта; набор номеров и характеристики сети должны совпадать с обучением.
Папки `dataset/`, `predictions/` и `reports/` исключены из Git.

## Обучение

Из корня репозитория выполните:

Windows:

```powershell
.\.venv\Scripts\python.exe scripts\final_train.py --nodes dataset\train_nodes.csv --lines dataset\train_lines.csv --out models\weights_retrained_numpy.joblib
```

Linux/macOS:

```bash
.venv/bin/python scripts/final_train.py --nodes dataset/train_nodes.csv --lines dataset/train_lines.csv --out models/weights_retrained_numpy.joblib
```

Скрипт подготавливает признаки, обучает регрессоры и классификатор, сохраняет веса в `models/weights_retrained_numpy.joblib` и метрики отложенной выборки в `reports/final_test.json`. В репозитории также находится готовая модель `models/weights_final_numpy.joblib`, поэтому для прогноза обучение запускать не обязательно.

## Получение прогнозов

По умолчанию используется `models/weights_final_numpy.joblib`.

Windows:

```powershell
.\.venv\Scripts\python.exe baseline_solution.py --nodes dataset\nodes.csv --lines dataset\lines.csv --out-dir predictions
```

Linux/macOS:

```bash
.venv/bin/python baseline_solution.py --nodes dataset/nodes.csv --lines dataset/lines.csv --out-dir predictions
```

Чтобы получить прогноз с весами, созданными командой обучения, укажите их явно:

Windows:

```powershell
.\.venv\Scripts\python.exe baseline_solution.py --nodes dataset\nodes.csv --lines dataset\lines.csv --out-dir predictions --weights models\weights_retrained_numpy.joblib
```

Linux/macOS:

```bash
.venv/bin/python baseline_solution.py --nodes dataset/nodes.csv --lines dataset/lines.csv --out-dir predictions --weights models/weights_retrained_numpy.joblib
```

Скрипт создаёт `predictions/` и записывает `pred_nodes.csv` и `pred_lines.csv`.

## Состав проекта

- `scripts/final_train.py` — подготовка признаков, обучение и экспорт numpy-весов.
- `scripts/final_compare_flags.py`, `src/tab_v3.py`, `src/grid_lib.py` и `src/grid_mlp.py` — компоненты подготовки данных и обучения.
- `baseline_solution.py` и `src/final.py` — формирование прогнозов.
- `models/weights_final_numpy.joblib` — готовые веса.
- `requirements.txt` и `requirements-inference.txt` — полные и облегчённые зависимости.

Дополнительные конфигурационные файлы не нужны. Пароли и токены не используются.
