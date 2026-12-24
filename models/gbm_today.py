"""Gradient boosting on PM2.5 measured up to today plus the calendar."""

from smogbench.baselines import GBM
from smogbench.features import TODAY_FEATS

NAME = "gbm_today"
DESCRIPTION = "Градиентный бустинг: замеры до сегодня + календарь"
ORACLE = False


class Model(GBM):
    def __init__(self):
        super().__init__(TODAY_FEATS)
