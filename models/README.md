# Модели

Каждый `.py` в этой папке (кроме начинающихся с `_`) - участник бенчмарка. Файл должен определить:

```python
NAME = "my_model"            # совпадает с именем файла
DESCRIPTION = "Что делает модель, одной строкой"
ORACLE = False               # True, если использует то, что неизвестно вечером дня D (например, era5_*)


class Model:
    def fit(self, train, city):
        """train: pandas.DataFrame, все строки до 2024-02-05, с колонкой target. city: almaty | bishkek | tashkent."""

    def predict(self, history):
        """history: все строки до дня D включительно, БЕЗ target. Вернуть float: прогноз PM2.5 на D+1."""
```

Оценщик вызывает `predict` по одному разу на каждый тестовый день, поэтому строк после дня D модель не видит. Колонки описаны в `src/smogbench/features.py`. Готовые блоки: `smogbench.baselines.GBM`, `smogbench.baselines.WalkForwardCalibratedCAMS`.

Правила:
- Признаки `era5_*` - это фактическая погода завтра. Модель с ними ставьте `ORACLE = True`; в рейтинге она не участвует.
- Гиперпараметры подбирайте только на обучающих данных (например, кросс-валидацией по годам внутри `fit`).
- Фиксируйте `random_state`, чтобы результат воспроизводился.

Проверить локально:

```bash
smogbench score models/my_model.py --no-save    # только посмотреть
smogbench score models/my_model.py              # записать results/ и LEADERBOARD.md для PR
```
