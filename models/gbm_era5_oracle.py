"""Upper bound: gbm_today plus tomorrow's *actual* weather (ERA5 reanalysis).

Not achievable in practice: the weather of tomorrow is not known tonight.
"""

from smogbench.baselines import GBM
from smogbench.features import ERA5_FEATS, TODAY_FEATS

NAME = "gbm_era5_oracle"
DESCRIPTION = "Как gbm_forecast, но с фактической погодой завтра (ERA5): верхняя граница"
ORACLE = True


class Model(GBM):
    def __init__(self):
        super().__init__(TODAY_FEATS + ERA5_FEATS)
