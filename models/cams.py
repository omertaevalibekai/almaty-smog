"""Copernicus CAMS PM2.5 forecast for tomorrow, daily mean, as is."""

NAME = "cams"
DESCRIPTION = "Прогноз CAMS (Copernicus) без изменений"
ORACLE = False


class Model:
    def fit(self, train, city):
        pass

    def predict(self, history):
        return float(history["cams_tomorrow"].iloc[-1])
