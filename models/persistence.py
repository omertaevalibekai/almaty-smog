"""Reference forecast: tomorrow's PM2.5 equals today's."""

NAME = "persistence"
DESCRIPTION = "«Завтра как сегодня»: среднее PM2.5 за сегодня"
ORACLE = False


class Model:
    def fit(self, train, city):
        pass

    def predict(self, history):
        return float(history["pm_today"].iloc[-1])
