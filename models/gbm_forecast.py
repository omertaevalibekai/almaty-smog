"""gbm_today plus the weather forecast for tomorrow.

Trained on ERA5 (the only long history), applied to the ECMWF forecast issued the
day before (the archive starts 2024-02-05), i.e. what is available in practice.
"""

from smogbench.baselines import GBM
from smogbench.features import ERA5_FEATS, FORECAST_FEATS, TODAY_FEATS

NAME = "gbm_forecast"
DESCRIPTION = "Градиентный бустинг: замеры до сегодня + календарь + прогноз погоды ECMWF на завтра"
ORACLE = False


class Model(GBM):
    def __init__(self):
        super().__init__(TODAY_FEATS + ERA5_FEATS, test_features=TODAY_FEATS + FORECAST_FEATS)
