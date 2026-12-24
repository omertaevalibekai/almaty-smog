"""Mean PM2.5 of the same ISO week in the training years."""

NAME = "climatology"
DESCRIPTION = "Среднее за ту же неделю года в обучающих годах"
ORACLE = False


class Model:
    def fit(self, train, city):
        self.by_week = train.groupby("week")["target"].mean()
        self.overall = float(train["target"].mean())

    def predict(self, history):
        return float(self.by_week.get(int(history["week"].iloc[-1]), self.overall))
