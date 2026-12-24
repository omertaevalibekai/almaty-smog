"""CAMS after seasonal quantile mapping, refitted monthly on the previous 365 days."""

from smogbench.baselines import WalkForwardCalibratedCAMS

NAME = "cams_calibrated"
DESCRIPTION = "CAMS, откалиброванный по замерам (quantile mapping, скользящее окно 365 дней)"
ORACLE = False


class Model(WalkForwardCalibratedCAMS):
    pass
