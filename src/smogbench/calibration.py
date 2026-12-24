"""Seasonal empirical quantile mapping: CAMS forecast -> observed PM2.5 distribution."""

import numpy as np

from .config import HEATING_MONTHS

QUANTILES = np.linspace(0.01, 0.99, 99)


def fit_quantile_map(cams, obs, months) -> dict:
    cams, obs, months = np.asarray(cams, float), np.asarray(obs, float), np.asarray(months)
    table = {}
    for season, is_heat in [("heating", True), ("warm", False)]:
        sel = np.isin(months, HEATING_MONTHS) == is_heat
        if sel.sum() < 10:  # too few days: identity map
            table[season] = {
                "cams": QUANTILES.tolist(),
                "obs": QUANTILES.tolist(),
                "n_days": int(sel.sum()),
                "identity": True,
            }
            continue
        table[season] = {
            "cams": np.quantile(cams[sel], QUANTILES).round(2).tolist(),
            "obs": np.quantile(obs[sel], QUANTILES).round(2).tolist(),
            "n_days": int(sel.sum()),
        }
    return table


def apply_quantile_map(table: dict, cams, months) -> np.ndarray:
    cams, months = np.asarray(cams, float), np.asarray(months)
    out = np.empty(len(cams))
    for i, (x, m) in enumerate(zip(cams, months, strict=True)):
        t = table["heating" if m in HEATING_MONTHS else "warm"]
        if t.get("identity"):
            out[i] = x
            continue
        qc, qo = np.array(t["cams"]), np.array(t["obs"])
        # above the top quantile: keep the top offset (additive extrapolation is stable)
        out[i] = qo[-1] + (x - qc[-1]) if x > qc[-1] else np.interp(x, qc, qo)
    return out
