# smogbench: прогноз смога на завтра в Алматы, Бишкеке и Ташкенте

[![ci](https://github.com/omertaevalibekai/almaty-smog/actions/workflows/ci.yml/badge.svg)](https://github.com/omertaevalibekai/almaty-smog/actions/workflows/ci.yml)
[![data](https://img.shields.io/badge/data-v1-blue)](https://github.com/omertaevalibekai/almaty-smog/releases/tag/data-v1)

Открытый воспроизводимый бенчмарк. Вопрос: насколько хорошо можно вечером предсказать среднесуточный PM2.5 на завтра и насколько точны существующие прогнозы. Любой может прислать модель или проверку гипотезы, CI сам посчитает результат на замороженных данных и напишет его в PR.

> **English abstract.** An open, reproducible benchmark for next-day PM2.5 forecasting in three Central Asian basin cities, using US diplomatic monitors as ground truth (2018-2025). Over 1268 test days (Feb 2024 - Nov 2025), the Copernicus CAMS forecast predicted none of the 151 days above 55 µg/m³. A gradient-boosting model on same-day measurements plus the day-ahead ECMWF weather forecast is the only method that significantly beats persistence, and only in Almaty. Models are scored by a leak-proof walk-forward harness in CI.

## Результаты

Полная таблица: **[LEADERBOARD.md](LEADERBOARD.md)**. Методология, допущения и угрозы валидности: **[METHODOLOGY.md](METHODOLOGY.md)**.

![Доля дней со смогом, предсказанных накануне](results/figures/dirty_days_caught.png)

Тест: 625 / 297 / 346 дней (Алматы / Бишкек / Ташкент), из них дней со смогом (> 55 мкг/м³): 58 / 22 / 71.

| Модель | Алматы: MAE · поймано · ложн. | Бишкек | Ташкент |
|---|---|---|---|
| `cams` - прогноз Copernicus CAMS | 9.5 · **0**/58 · 0 | 11.0 · **0**/22 · 0 | 19.0 · **0**/71 · 0 |
| `cams_calibrated` - CAMS после калибровки по замерам | 10.6 · 45/58 · 47 | 18.4 · 13/22 · 35 | 23.1 · 59/71 · 42 |
| `persistence` - «завтра как сегодня» | 8.2 · 37/58 · 22 | 8.1 · 14/22 · 9 | 15.1 · 43/71 · 28 |
| `gbm_forecast` - замеры до сегодня + прогноз погоды ECMWF | **6.9** · 49/58 · 30 | 8.4 · 20/22 · 16 | 14.0 · 51/71 · 30 |

Основные выводы (подробнее в [METHODOLOGY.md](METHODOLOGY.md#результаты)):

1. **CAMS не предсказал ни одного дня со смогом ни в одном городе.** Дни он ранжирует неплохо (ранговая корреляция 0.57-0.80), но максимум его прогноза за весь тест 32-55 мкг/м³.
2. **Калибровка CAMS по замерам** поднимает долю пойманных дней со смогом до 59-83%, но средняя ошибка растёт, ложных тревог много.
3. **Только `gbm_forecast` и только в Алматы** значимо точнее правила «завтра как сегодня»: 95% интервал разницы MAE [-2.1, -0.7] мкг/м³. В Бишкеке и Ташкенте улучшение не доказано.
4. **Проверенные гипотезы** ([hypotheses.md](hypotheses.md)): осадки снижают смог (подтверждено во всех трёх городах), эффекта воскресенья нет, инверсия почти ничего не добавляет при той же температуре.

![Зима 2024/25](results/figures/winter_2024_25.png)

## Быстрый старт

```bash
git clone https://github.com/omertaevalibekai/almaty-smog && cd almaty-smog
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt && pip install -e . --no-deps
smogbench download-data      # снимок data-v1, 6 МБ, проверка sha256
smogbench verify-results     # пересчитать все модели и сверить с results/ (~2 мин)
pytest -q                    # тесты, без сети
```

Другие команды: `smogbench score models/<file>.py`, `smogbench leaderboard`, `smogbench figures`, `smogbench fetch` (заново скачать из первоисточников).

## Как прислать модель или гипотезу

- **Модель:** файл в `models/` с классом `Model` (`fit` и `predict`), см. [models/README.md](models/README.md).
- **Гипотеза:** скрипт в `experiments/` по образцу существующих, см. [CONTRIBUTING.md](CONTRIBUTING.md) и [открытые задачи](https://github.com/omertaevalibekai/almaty-smog/issues).

После открытия PR CI запускает код на замороженных данных, считает метрики и пишет их комментарием. Модель видит данные только до дня прогноза: это гарантирует оценщик и проверяет тест `tests/test_no_leakage.py`.

Для AI-агентов: [AGENTS.md](AGENTS.md).

## Структура

```
src/smogbench/   пакет: данные, признаки, оценщик, метрики, калибровка, графики, CLI
models/          модели-участники (базовые и присланные)
experiments/     проверки гипотез, каждая со своим JSON-результатом
results/         результаты моделей, прогнозы на тесте, графики (генерируются)
tests/           юнит-тесты и тест на утечку будущего
ci/, .github/    автооценка PR
```

## Данные

Снимок [data-v1](https://github.com/omertaevalibekai/almaty-smog/releases/tag/data-v1). Все источники бесплатные, лицензия CC BY 4.0:

| Что | Источник |
|---|---|
| PM2.5, почасово | датчики консульств США через архив [OpenAQ](https://openaq.org): Алматы 8876, Бишкек 8827, Ташкент 8881 |
| Погода | [Open-Meteo](https://open-meteo.com) Historical API (ERA5) |
| Прогноз погоды, выпущенный накануне | Open-Meteo Previous Runs API, ECMWF IFS 0.25° (с 05.02.2024) |
| Прогноз CAMS PM2.5 | Open-Meteo Air Quality API (Copernicus CAMS, с 08.2022) |

## Цитирование

См. [CITATION.cff](CITATION.cff). Проект исследовательский, не медицинский совет. Официальные предупреждения публикуют Казгидромет, Кыргызгидромет и Узгидромет.
