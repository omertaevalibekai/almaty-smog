"""gbm_today plus the CAMS forecast for tomorrow (trained on days with CAMS, from 2022-08)."""

from smogbench.baselines import GBM
from smogbench.features import TODAY_FEATS

NAME = "gbm_cams"
DESCRIPTION = "Градиентный бустинг: замеры до сегодня + календарь + CAMS на завтра"
ORACLE = False


class Model(GBM):
    def __init__(self):
        super().__init__(TODAY_FEATS + ["cams_tomorrow"], dropna=["cams_tomorrow"])
