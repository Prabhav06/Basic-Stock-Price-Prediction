import unittest
from pathlib import Path
import runpy
from sklearn.linear_model import LinearRegression

app = runpy.run_path(str(Path(__file__).with_name("Basic Stock Price Prediction.py")))


class StockTests(unittest.TestCase):
    def test_unknown_label(self):
        loader = app['DataLoader']()
        raw = loader.load_data('synthetic')
        self.assertEqual(loader.preprocess_data('classification').Date.max(),raw.Date.iloc[-2])

    def test_purged_folds(self):
        loader = app['DataLoader']()
        loader.load_data('synthetic')
        data = loader.preprocess_data().iloc[:100]
        seen = []

        class RecordingModel(LinearRegression):
            def fit(self, X, y):
                seen.append(len(X))
                return super().fit(X,y)

        result = app['Backtester'].backtest(data,RecordingModel(),['Close'],'regression',60,20)
        self.assertEqual(seen,[55,75])
        self.assertEqual(len(result),40)

    def test_short_series(self):
        with self.assertRaises(ValueError):
            app['Backtester'].backtest([],LinearRegression(),['Close'])
