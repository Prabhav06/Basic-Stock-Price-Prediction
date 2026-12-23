

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, precision_score


class DataLoader:
    """Fetches and engineers features from OHLCV market data."""

    def __init__(self, start_date=None, end_date=None):
        # Default: 20 years of history gives enough data for rolling backtests
        self.start_date = start_date or (datetime.now() - timedelta(days=20 * 365))
        self.end_date = end_date or datetime.now()
        self.data = None

    def load_data(self, source='yahoo'):
        """Load data from 'yahoo' or 'synthetic'."""
        if source == 'synthetic':
            return self._create_synthetic_data()
        elif source == 'yahoo':
            stock_code = input("Enter stock ticker symbol (e.g., AAPL, ^SPX): ").strip()
            return self._load_from_yahoo(stock_code)
        else:
            raise ValueError(f"Source '{source}' not supported. Use 'yahoo' or 'synthetic'.")

    def _create_synthetic_data(self):
        """Generate synthetic OHLCV data via a random walk (useful for offline testing)."""
        np.random.seed(42)
        dates = pd.date_range(start=self.start_date, end=self.end_date, freq='B')
        prices = np.cumsum(np.random.normal(0, 10, len(dates))) + 3000
        self.data = pd.DataFrame({
            'Date': dates,
            'Close': prices,
            'Volume': np.random.normal(1e6, 2e5, len(dates)),
            'Open': prices + np.random.normal(0, 5, len(dates)),
            'High': prices + np.abs(np.random.normal(5, 2, len(dates))),  
            'Low':  prices - np.abs(np.random.normal(5, 2, len(dates))),  
        })
        return self.data

    def _load_from_yahoo(self, stock_code):
        """Download historical OHLCV data via yfinance."""
        try:
            import yfinance as yf
            self.data = yf.download(
                stock_code,
                start=self.start_date.strftime('%Y-%m-%d'),
                end=self.end_date.strftime('%Y-%m-%d'),
                auto_adjust=True,  
            )
            if self.data.empty:
                raise ValueError("No prices returned")
            if isinstance(self.data.columns, pd.MultiIndex):
                self.data.columns = self.data.columns.get_level_values(0)
            self.data.reset_index(inplace=True)
            return self.data
        except Exception as e:
            print(f"Error downloading data: {e}")
            return None

    def preprocess_data(self, problem_type='regression'):
      
        if self.data is None:
            raise ValueError("Call load_data() before preprocess_data().")

        df = self.data.sort_values('Date').copy()
        if df['Date'].duplicated().any():
            raise ValueError('Duplicate trading dates')

        # Trend indicators
        df['SMA_20'] = df['Close'].rolling(20).mean()
        df['SMA_50'] = df['Close'].rolling(50).mean()
        df['Return'] = df['Close'].pct_change()

        # Target definition
        if problem_type == 'regression':
          
            df['Target'] = df['Close'].shift(-5)
        else:
            
            future = df['Close'].shift(-1)
            df['Target'] = (future > df['Close']).where(future.notna())

       
        for horizon in [2, 5, 60, 250, 1000]:
            rolling_avg = df['Close'].rolling(horizon).mean()
            df[f'Close_Ratio_{horizon}'] = df['Close'] / rolling_avg
            if problem_type == 'classification':
                
                df[f'Trend_{horizon}'] = df['Target'].shift(1).rolling(horizon).sum()

        df.dropna(inplace=True)
        self.data = df
        return df




class FeatureEngineer:
    """Returns the appropriate feature list for each problem type."""

    REGRESSION_FEATURES = ['Close', 'Volume', 'Open', 'High', 'Low', 'SMA_20', 'SMA_50', 'Return']
    CLASSIFICATION_FEATURES = (
        [f'Close_Ratio_{h}' for h in [2, 5, 60, 250, 1000]] +
        [f'Trend_{h}'       for h in [2, 5, 60, 250, 1000]]
    )

    @classmethod
    def get_features(cls, problem_type='classification'):
        if problem_type == 'classification':
            return cls.CLASSIFICATION_FEATURES
        return cls.REGRESSION_FEATURES




class ModelBuilder:
    """Wraps sklearn estimators with a consistent train/predict interface."""

    def __init__(self, problem_type='classification'):
        self.problem_type = problem_type
        self.model = self._create_model()

    def _create_model(self):
        if self.problem_type == 'regression':
            return LinearRegression()

        return RandomForestClassifier(n_estimators=200, min_samples_split=50, random_state=1)

    def train(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)




class Backtester:
    """
    Rolling walk-forward backtesting.
    Trains only on past data at each step → no look-ahead bias.
    start=2500 requires ~10 years of daily data before the first test window.
    step=250  ≈ 1 trading year per window.
    """

    @staticmethod
    def backtest(data, model, features, problem_type='classification', start=2500, step=250):
        gap = 5 if problem_type == 'regression' else 1
        if step <= 0 or not gap < start < len(data):
            raise ValueError("Need positive step and more history than the training window")
        all_predictions = []
        for i in range(start, len(data), step):
            train = data.iloc[:i-gap]
            test  = data.iloc[i:i + step]
            preds = Backtester._predict_window(train, test, features, clone(model))
            all_predictions.append(preds)
        return pd.concat(all_predictions)

    @staticmethod
    def _predict_window(train, test, features, model):
        model.fit(train[features], train['Target'])
        preds = model.predict(test[features])
        return pd.DataFrame({
            'Target':      test['Target'].values,
            'Predictions': preds,
        }, index=test.index)


class FinancialAnalyzer:
    """Orchestrates data loading → feature engineering → training → evaluation."""

    def __init__(self, problem_type='classification'):
        self.problem_type = problem_type
        self.loader   = DataLoader()
        self.features = FeatureEngineer.get_features(problem_type)
        self.model    = ModelBuilder(problem_type)
        self.results  = {}

    def run_full_analysis(self):
        """End-to-end pipeline: load → preprocess → train → backtest → evaluate → plot."""
        self.loader.load_data('yahoo')
        self.loader.preprocess_data(self.problem_type)
        data = self.loader.data

        # Hold out the last 100 rows as a final test set
        gap = 5 if self.problem_type == 'regression' else 1
        train_data = data.iloc[:-(100 + gap)]
        if len(train_data) <= 2500:
            raise ValueError('Insufficient history after feature warmup. Use a longer series.')
        test_data  = data.iloc[-100:]

        self.model.train(train_data[self.features], train_data['Target'])
        test_preds = self.model.predict(test_data[self.features])

        backtest_preds = Backtester.backtest(
            train_data, self.model.model, self.features, self.problem_type
        )

        self._evaluate(test_data['Target'], test_preds, backtest_preds)
        self._plot(test_data['Target'], test_preds)
        return self.results

    def _evaluate(self, y_test, test_preds, backtest_preds):
        self.results = {
            'test_metrics':       self._metrics(y_test, test_preds),
            'backtest_metrics':   self._metrics(backtest_preds['Target'], backtest_preds['Predictions']),
            'feature_importances': self._feature_importances(),
        }

    def _metrics(self, y_true, y_pred):
        if self.problem_type == 'regression':
            return {
                'mse': mean_squared_error(y_true, y_pred),
                'r2':  r2_score(y_true, y_pred),
            }
        return {
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'positive_rate': float(np.mean(y_true)),
            'predicted_positive': int(np.sum(y_pred)),
            'samples': len(y_true),
        }

    def _feature_importances(self):
        if self.problem_type == 'regression':
            return dict(zip(self.features, self.model.model.coef_))
        return dict(zip(self.features, self.model.model.feature_importances_))

    def _plot(self, y_true, y_pred):
        plt.figure(figsize=(12, 6))
        if self.problem_type == 'regression':
            plt.scatter(y_true, y_pred, alpha=0.5)
            lims = [y_true.min(), y_true.max()]
            plt.plot(lims, lims, 'r--', label='Perfect fit')
            plt.title("Regression: Actual vs Predicted Prices")
            plt.xlabel("Actual Price")
            plt.ylabel("Predicted Price")
            plt.legend()
        else:
            pd.DataFrame({'Actual': y_true.values, 'Predicted': y_pred},
                         index=y_true.index).plot(title='Classification: Actual vs Predicted Direction')
        plt.tight_layout()
        plt.show()




if __name__ == "__main__":
    print("=" * 50)
    print("   STOCK PRICE ANALYSIS SYSTEM")
    print("=" * 50)

    # --- Regression ---
    print("\n[1/2] Running Regression Analysis...")
    regressor = FinancialAnalyzer(problem_type='regression')
    reg = regressor.run_full_analysis()

    print("\n=== Regression Results ===")
    print(f"  Test R² Score : {reg['test_metrics']['r2']:.4f}")
    print(f"  Backtest MSE  : {reg['backtest_metrics']['mse']:.2f}")
    print("  Top Feature Coefficients:")
    for feat, coef in sorted(reg['feature_importances'].items(), key=lambda x: abs(x[1]), reverse=True)[:5]:
        print(f"    {feat}: {coef:.4f}")

    # --- Classification ---
    print("\n[2/2] Running Classification Analysis...")
    classifier = FinancialAnalyzer(problem_type='classification')
    cls = classifier.run_full_analysis()

    print("\n=== Classification Results ===")
    print(f"  Test Precision    : {cls['test_metrics']['precision']:.4f}")
    print(f"  Backtest Precision: {cls['backtest_metrics']['precision']:.4f}")
    print("  Top Feature Importances:")
    for feat, imp in sorted(cls['feature_importances'].items(), key=lambda x: x[1], reverse=True)[:5]:
        print(f"    {feat}: {imp:.4f}")

