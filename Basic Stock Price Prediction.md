## **Stock Price Analysis System** 

and evaluates machine learning models on market data. The system supports two analytical paradigms: **Regression** (predicting future continuous prices) and **Classification** (predicting binary price direction). 

It implements structural safeguards like **Walk-Forward Backtesting** to eliminate lookahead bias and features advanced feature scaling metrics to address the nonstationary nature of financial time-series data. 

## **� Key Features** 

- **Multi-Paradigm Engine:** Seamlessly transitions between Linear Regression (for price forecasting) and Random Forest Classifiers (for trend direction). 

- **Automated Data Ingestion:** adjust (for splits/dividends), and format historical market data. 

- **Stationary Feature Engineering:** pipeline by transforming raw asset metrics into normalized rolling ratios and historical trend frequencies. 

- **Leakage-Free Backtesting:** wrapper that trains _only_ on past data relative to each moving test window. 

## **� Installation & Setup** 

Ensure you have Python 3.8+ installed. You can install the required packages using the snippet below. 

## **1. Prerequisites** 

Bash 

## **2. Running the Pipeline** 

Run the main script directly from your terminal: 

Bash 

python main.py 

Upon execution, the terminal will prompt you twice (once for the regression loop, once for classification) to enter a stock ticker (e.g., AAPL or ^SPX). 

## **� Architecture & Component Design** 

The codebase relies on an object-oriented layout separated by discrete responsibilities: 

**==> picture [352 x 168] intentionally omitted <==**

**----- Start of picture text -----**<br>
┌─────────────────┐      ┌─────────────────┐      ┌─────────────────┐<br>│   DataLoader    │ ───> │ FeatureEngineer │ ───> │  ModelBuilder   │<br>└─────────────────┘      └─────────────────┘      └─────────────────┘<br>         │                                                 │<br>▼ ▼<br>┌─────────────────┐                               ┌─────────────────┐<br>│   Backtester    │ <─────────────────────────────│FinancialAnalyzer│<br>└─────────────────┘                               └─────────────────┘<br>**----- End of picture text -----**<br>


## **DataLoader** 

Fetches 20 years of historical daily market data. It handles raw structural configurations, drops look-ahead missing values safely after shifting targets, and includes a fallback synthetic random-walk data generator for o�line debugging. 

## **FeatureEngineer** 

Segregates features depending on the analytical target: 

- **Regression Features:** Uses structural price data (Close, Open, High, Low, Volume), moving averages (SMA_20, SMA_50), and immediate momentum (Return). 

- Dynamically creates scales across various horizons 

- ($2, 5, 60, 250, 1000$ days) calculating both Close_Ratio (current close relative to historical mean) and Trend tracking vectors. 

## **ModelBuilder** 

Wraps the underlying scikit-learn algorithms. 

**� Design Choice:** high structural threshold deliberately prevents the Random Forest from memorizing high-frequency market noise. 

## **Backtester** 

Implements a rolling evaluation over time. It anchors on a historical data threshold (defaults to 2,500 trading days) and slides forward in 1-year blocks (step=250), ensuring the model never uses future information to predict past results. 

## **FinancialAnalyzer** 

holdouts (the most recent 100 trading days), processes metric calculations (MSE, R², and Precision), and renders performance visualizations via Matplotlib. 

## **� Evaluation Outputs** 

The pipeline automatically provides quantitative metrics and graphical feedback: 

## **1. Quantitative Printouts** 

Plaintext 

================================================== 

STOCK PRICE ANALYSIS SYSTEM 

================================================== 

[1/2] Running Regression Analysis... 

Enter stock ticker symbol (e.g., AAPL, ^SPX): AAPL 

=== Regression Results === 

Test R² Score : 0.9124 Backtest MSE  : 45.21 

Top Feature Coe�icients: ... 

Enter stock ticker symbol (e.g., AAPL, ^SPX): AAPL 

Test Precision    : 0.5421 

Backtest Precision: 0.5289 

Top Feature Importances: ... 

## **2. Visualizations** 

- **Regression:** A scatter plot mapping Actual vs. Predicted Prices against a 45degree perfect fit reference vector. 

- A comparative step timeline tracking predicted directional 

- triggers alongside structural actual movements. 

## **warning Disclaimers** 

- **Look-Ahead Shift:** The target windows use forward-shifting operations (shift(-5) and shift(-1)). This data requires careful isolation during live testing or production deployment. 

- **Financial Risk:** This system is built entirely for educational and testing purposes. Past backtest e�iciencies are not indicative of live ecosystem returns. 

