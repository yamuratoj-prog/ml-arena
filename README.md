# ML Arena

Пайплайн для табличной классификации на Python: несколько моделей сравниваются
на кросс-валидации, для лучшей подбираются гиперпараметры, результат проверяется
на отложенной выборке и выводится в виде дашборда.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

![Dashboard](dashboard.png)

## Что делает проект

- Сравнивает 4 модели на стратифицированной k-fold кросс-валидации
- Подбирает гиперпараметры лучшей модели (RandomizedSearchCV)
- Исключает утечку данных: масштабирование находится внутри `Pipeline`
- Считает метрики на тесте и 95% доверительный интервал ROC-AUC (бутстреп)
- Строит дашборд: ROC, матрица ошибок, Precision-Recall, калибровка, важность признаков
- Фиксирует seed, поэтому результаты воспроизводятся; запуск занимает около 6 секунд

## Модели

| Модель | Тип |
|---|---|
| Logistic Regression | линейная |
| SVM (RBF) | ядровая, с калибровкой вероятностей |
| Random Forest | ансамбль деревьев |
| Gradient Boosting | HistGradientBoostingClassifier |

## Установка и запуск

```bash
git clone https://github.com/yamuratoj-prog/ml-arena.git
cd ml-arena

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run.py
```

Параметры:

```bash
python run.py --seed 7 --iters 50
```

После запуска в папке проекта обновляются `dashboard.png`, `best_model.joblib`
(обученная модель) и `metrics.json` (метрики и лучшие параметры).

## Результаты

Датасет: Breast Cancer Wisconsin (569 объектов, 30 признаков), разбиение 80/20.

Кросс-валидация, 5 фолдов, обучающая выборка:

| Модель | ROC-AUC | F1 | Accuracy |
|---|---|---|---|
| Logistic Regression | 0.996 ± 0.005 | 0.983 | 0.978 |
| SVM (RBF) | 0.996 ± 0.005 | 0.975 | 0.969 |
| Gradient Boosting | 0.994 ± 0.003 | 0.970 | 0.963 |
| Random Forest | 0.990 ± 0.007 | 0.972 | 0.965 |

Тестовая выборка, лучшая модель (Logistic Regression):

| ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| 0.995 | 0.997 | 0.983 | 0.986 | 0.986 | 0.986 |

95% доверительный интервал ROC-AUC: 0.984 - 1.000.

## Структура

```
ml-arena/
  run.py            точка входа
  config.py         конфигурация
  data.py           загрузка и разбиение данных
  models.py         модели и пространства поиска
  evaluation.py     кросс-валидация, тюнинг, метрики
  visuals.py        дашборд
  dashboard.png     пример результата
  requirements.txt
  LICENSE
```

## Свои данные

1. Замените `load_data()` в `data.py`: функция должна вернуть `X` (DataFrame) и `y` (Series).
2. Для новой модели добавьте её в `make_pipeline()` и `MODEL_NAMES` в `models.py`,
   а сетку параметров в `SEARCH_SPACES`.
3. Для категориальных признаков добавьте `ColumnTransformer` с `OneHotEncoder`
   в `make_pipeline()`.

## Лицензия

MIT, см. файл LICENSE.
