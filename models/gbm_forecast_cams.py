"""gbm_forecast plus the CAMS forecast for tomorrow.

Idea (written before scoring): CAMS ranks days well (rank correlation 0.57-0.80)
but misses the level; the weather forecast carries the local meteorology. Together
they might beat gbm_forecast. Cost: CAMS exists only from 2022-08, so the model
trains on ~1.5 years instead of ~4. Success: mean skill above gbm_forecast (+0.068).
"""

from smogbench.baselines import GBM
from smogbench.features import ERA5_FEATS, FORECAST_FEATS, TODAY_FEATS

NAME = "gbm_forecast_cams"
DESCRIPTION = "Градиентный бустинг: замеры до сегодня + календарь + прогноз погоды ECMWF + CAMS на завтра"
ORACLE = False


class Model(GBM):
    def __init__(self):
        super().__init__(
            TODAY_FEATS + ERA5_FEATS + ["cams_tomorrow"],
            test_features=TODAY_FEATS + FORECAST_FEATS + ["cams_tomorrow"],
            dropna=["cams_tomorrow"],
        )
