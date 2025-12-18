# app.py

from flask import Flask, request, jsonify
from flask_cors import CORS

import yfinance as yf
import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
)

# -------------------------------------------------
# FLASK APP
# -------------------------------------------------

app = Flask(__name__)
CORS(app)


# -------------------------------------------------
# DATA DOWNLOAD
# -------------------------------------------------

def fetch_stock_data(symbol: str, start_date: str) -> pd.DataFrame:
    """
    Download OHLCV data from Yahoo Finance starting at a user-chosen date.
    We let yfinance choose the end date (usually 'today').
    """

    df = yf.download(
        symbol,
        start=start_date,
        auto_adjust=True,
        progress=False,
    )

    if df.empty:
        raise ValueError("No data returned. Check symbol or start_date.")

    # Flatten MultiIndex (some Yahoo tickers return it)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Keep only OHLCV
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()

    return df


# -------------------------------------------------
# FEATURE ENGINEERING (SUPERSET FOR ALL 3 MODELS)
# -------------------------------------------------

def compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0).rolling(window).mean()
    loss = -delta.where(delta < 0, 0.0).rolling(window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build ALL features required by:
      - LinearRegression_StockPred.py
      - RandomForest_StockPred.py
      - XGBoost_StockPred.py
    """

    data = df.copy()

    # ----- BASIC STUFF -----
    data["Range"] = data["High"] - data["Low"]
    data["Return"] = data["Close"].pct_change()
    data["MA_5"] = data["Close"].rolling(5).mean()
    data["MA_10"] = data["Close"].rolling(10).mean()
    data["Vol_Change"] = data["Volume"].pct_change()
    data["Price_MA5_Ratio"] = data["Close"] / data["MA_5"]

    # RSI (used in RF + XGB)
    data["RSI_14"] = compute_rsi(data["Close"], window=14)

    # ----- XGBOOST EXTRA FEATURES -----
    # EMAs
    data["EMA_5"] = data["Close"].ewm(span=5).mean()
    data["EMA_12"] = data["Close"].ewm(span=12).mean()
    data["EMA_26"] = data["Close"].ewm(span=26).mean()
    data["EMA_Ratio"] = data["EMA_5"] / data["EMA_26"]
    data["MACD"] = data["EMA_12"] - data["EMA_26"]

    # Volatility of returns
    data["Volatility_10"] = data["Return"].rolling(10).std()

    # ATR(14)
    true_range = pd.concat(
        [
            data["High"] - data["Low"],
            (data["High"] - data["Close"].shift()).abs(),
            (data["Low"] - data["Close"].shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)
    data["ATR_14"] = true_range.rolling(14).mean()

    # Price channel (20-day)
    window = 20
    data["Channel_High"] = data["High"].rolling(window).max()
    data["Channel_Low"] = data["Low"].rolling(window).min()
    data["Channel_Pos"] = (data["Close"] - data["Channel_Low"]) / (
        data["Channel_High"] - data["Channel_Low"]
    )

    # Target → next-day close
    data["Target_Next_Close"] = data["Close"].shift(-1)

    # Clean infinities
    data.replace([np.inf, -np.inf], np.nan, inplace=True)

    return data


# -------------------------------------------------
# METRIC UTILITIES
# -------------------------------------------------

def evaluate_regression(y_test, y_pred):
    """
    Returns the same metrics your scripts print:
    R², MAE, RMSE, MAPE, Accuracy% (100 - MAPE%), Direction Accuracy%.
    """

    r2 = float(r2_score(y_test, y_pred))
    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mape = float(mean_absolute_percentage_error(y_test, y_pred))

    accuracy_pct = 100.0 - (mape * 100.0)

    actual_dir = np.sign(y_test[1:] - y_test[:-1])
    predicted_dir = np.sign(y_pred[1:] - y_pred[:-1])
    direction_accuracy = float(np.mean(actual_dir == predicted_dir) * 100.0)

    return {
        "r2": r2,
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
        "accuracy_pct": accuracy_pct,
        "direction_accuracy": direction_accuracy,
    }


# -------------------------------------------------
# CORE TRAINING LOGIC (3 MODELS)
# -------------------------------------------------

def train_and_evaluate_models(data: pd.DataFrame) -> dict:
    """
    Uses the same feature sets and hyperparameters as:
      - LinearRegression_StockPred.py
      - RandomForest_StockPred.py
      - XGBoost_StockPred.py

    Returns:
      - models[model_name] with metrics + next-day prediction + signal
      - chart_data: global timeline + per-model charts
    """

    # full_data: keep NaNs for alignment, last row for "tomorrow" pred
    full_data = data.copy()

    # training data: only rows with all features + target available
    train_data = data.dropna().copy()
    print(train_data.tail())
    if len(train_data) < 30:
        raise ValueError("Not enough rows after feature engineering.")

    today_close = float(train_data["Close"].iloc[-1])

    # ---- feature sets per model ----
    lr_features = [
        "Open", "High", "Low", "Close", "Volume",
        "Range", "Return", "MA_5", "MA_10",
        "Vol_Change", "Price_MA5_Ratio",
    ]

    rf_features = [
        "Open", "High", "Low", "Close", "Volume",
        "Range", "Return",
        "MA_5", "MA_10",
        "Vol_Change",
        "Price_MA5_Ratio",
        "RSI_14",
    ]

    xgb_features = [
        "Open", "High", "Low", "Close", "Volume",
        # price geometry
        "Range",
        # trend + momentum
        "Return", "MA_5", "MA_10",
        "EMA_Ratio", "MACD",
        # oscillators
        "RSI_14",
        # volatility
        "Volatility_10", "ATR_14",
        # breakout
        "Channel_Pos",
    ]

    y_all = train_data["Target_Next_Close"].values

    results = {}
    per_model_charts = {}

    # Helper to avoid repetition
    def make_signal(pred_price: float) -> str:
        return "UP" if float(pred_price) > today_close else "DOWN"

    # -------------------------------------------------
    # 1) LINEAR REGRESSION
    # -------------------------------------------------

    X_lr = train_data[lr_features].values
    X_train, X_test, y_train, y_test = train_test_split(
        X_lr, y_all, test_size=0.2, shuffle=False, random_state=42
    )

    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)

    y_pred = lr_model.predict(X_test)

    metrics_lr = evaluate_regression(y_test, y_pred)

    # REAL inference for tomorrow
    last_row = train_data.dropna().iloc[-1]
    last_feats = last_row[lr_features].values.reshape(1, -1)
    next_pred = float(lr_model.predict(last_feats)[0])

    # signal based on tomorrow vs latest close
    signal = make_signal(next_pred)

    # Full-series predictions (for global timeline chart)
    lr_full_preds = lr_model.predict(train_data[lr_features].values).tolist()

    # data for per-model 4 charts (scatter, sorted, residuals, trend)
    sorted_idx = np.argsort(y_test)
    y_test_sorted = y_test[sorted_idx]
    y_pred_sorted = y_pred[sorted_idx]
    residuals = (y_test - y_pred).tolist()

    per_model_charts["linear"] = {
        "scatter": {
            "actual": y_test.tolist(),
            "pred": y_pred.tolist(),
        },
        "sorted": {
            "actual": y_test_sorted.tolist(),
            "pred": y_pred_sorted.tolist(),
        },
        "residuals": residuals,
        # trend uses shared structure; front-end can reuse from global trend
    }

    results["linear"] = {
        "regression": {
            "next_day_price": next_pred,
            "r2": metrics_lr["r2"],
            "mae": metrics_lr["mae"],
            "rmse": metrics_lr["rmse"],
            "mape": metrics_lr["mape"],
            "accuracy_pct": metrics_lr["accuracy_pct"],
        },
        "classification": {
            # "classification" here is really directional stats
            "signal": signal,
            "accuracy": metrics_lr["direction_accuracy"] / 100.0,
            "f1": 0.0,
            "direction_accuracy_pct": metrics_lr["direction_accuracy"],
        },
    }

    # -------------------------------------------------
    # 2) RANDOM FOREST
    # -------------------------------------------------

    X_rf = train_data[rf_features].values
    X_train, X_test, y_train, y_test = train_test_split(
        X_rf, y_all, test_size=0.2, shuffle=True, random_state=42
    )

    rf_model = RandomForestRegressor(
        n_estimators=400,
        max_depth=12,
        min_samples_split=4,
        random_state=42,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)

    y_pred = rf_model.predict(X_test)

    metrics_rf = evaluate_regression(y_test, y_pred)

    last_feats_rf = last_row[rf_features].values.reshape(1, -1)
    next_pred_rf = float(rf_model.predict(last_feats_rf)[0])
    signal_rf = make_signal(next_pred_rf)

    rf_full_preds = rf_model.predict(train_data[rf_features].values).tolist()

    sorted_idx = np.argsort(y_test)
    y_test_sorted = y_test[sorted_idx]
    y_pred_sorted = y_pred[sorted_idx]
    residuals = (y_test - y_pred).tolist()

    per_model_charts["random_forest"] = {
        "scatter": {
            "actual": y_test.tolist(),
            "pred": y_pred.tolist(),
        },
        "sorted": {
            "actual": y_test_sorted.tolist(),
            "pred": y_pred_sorted.tolist(),
        },
        "residuals": residuals,
    }

    results["random_forest"] = {
        "regression": {
            "next_day_price": next_pred_rf,
            "r2": metrics_rf["r2"],
            "mae": metrics_rf["mae"],
            "rmse": metrics_rf["rmse"],
            "mape": metrics_rf["mape"],
            "accuracy_pct": metrics_rf["accuracy_pct"],
        },
        "classification": {
            "signal": signal_rf,
            "accuracy": metrics_rf["direction_accuracy"] / 100.0,
            "f1": 0.0,
            "direction_accuracy_pct": metrics_rf["direction_accuracy"],
        },
    }

    # -------------------------------------------------
    # 3) XGBOOST
    # -------------------------------------------------

    X_xgb = train_data[xgb_features].values
    X_train, X_test, y_train, y_test = train_test_split(
        X_xgb, y_all, test_size=0.2, shuffle=True, random_state=42
    )

    xgb_model = XGBRegressor(
        n_estimators=500,
        learning_rate=0.03,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
    )
    xgb_model.fit(X_train, y_train)

    y_pred = xgb_model.predict(X_test)

    metrics_xgb = evaluate_regression(y_test, y_pred)

    last_feats_xgb = last_row[xgb_features].values.reshape(1, -1)
    next_pred_xgb = float(xgb_model.predict(last_feats_xgb)[0])
    signal_xgb = make_signal(next_pred_xgb)

    xgb_full_preds = xgb_model.predict(train_data[xgb_features].values).tolist()

    sorted_idx = np.argsort(y_test)
    y_test_sorted = y_test[sorted_idx]
    y_pred_sorted = y_pred[sorted_idx]
    residuals = (y_test - y_pred).tolist()

    per_model_charts["xgboost"] = {
        "scatter": {
            "actual": y_test.tolist(),
            "pred": y_pred.tolist(),
        },
        "sorted": {
            "actual": y_test_sorted.tolist(),
            "pred": y_pred_sorted.tolist(),
        },
        "residuals": residuals,
    }

    results["xgboost"] = {
        "regression": {
            "next_day_price": next_pred_xgb,
            "r2": metrics_xgb["r2"],
            "mae": metrics_xgb["mae"],
            "rmse": metrics_xgb["rmse"],
            "mape": metrics_xgb["mape"],
            "accuracy_pct": metrics_xgb["accuracy_pct"],
        },
        "classification": {
            "signal": signal_xgb,
            "accuracy": metrics_xgb["direction_accuracy"] / 100.0,
            "f1": 0.0,
            "direction_accuracy_pct": metrics_xgb["direction_accuracy"],
        },
    }

    # -------------------------------------------------
    # BEST MODEL PICK (still by RMSE / direction F1-ish)
    # -------------------------------------------------

    best_reg_model = min(
        results.items(),
        key=lambda item: item[1]["regression"]["rmse"],
    )[0]

    best_clf_model = max(
        results.items(),
        key=lambda item: item[1]["classification"]["accuracy"],
    )[0]

    # -------------------------------------------------
    # GLOBAL TIMELINE CHART DATA
    # -------------------------------------------------

    dates = [idx.strftime("%Y-%m-%d") for idx in train_data.index]
    actual_close = train_data["Close"].tolist()

    timeline_chart = {
        "dates": dates,
        "actual": actual_close,
        "predictions": {
            "linear": lr_full_preds,
            "random_forest": rf_full_preds,
            "xgboost": xgb_full_preds,
        },
    }

    # Shared trend view (Close + MA5 + MA10)
    trend_chart = {
        "dates": dates,
        "close": train_data["Close"].tolist(),
        "ma_5": train_data["MA_5"].tolist(),
        "ma_10": train_data["MA_10"].tolist(),
    }

    chart_data = {
        "timeline": timeline_chart,
        "trend": trend_chart,
        "per_model": per_model_charts,
    }

    return {
        "models": results,
        "best_models": {
            "regression": best_reg_model,
            "classification": best_clf_model,
        },
        "chart_data": chart_data,
    }


# -------------------------------------------------
# ROUTES
# -------------------------------------------------

@app.route("/")
def home():
    return jsonify({"status": "Stock ML API running"})


@app.route("/predict", methods=["POST"])
def predict():
    try:
        body = request.get_json() or {}

        symbol = body.get("symbol")
        start_date = body.get("start_date")  # "YYYY-MM-DD"

        if not symbol:
            return jsonify({"error": "symbol is required"}), 400

        if not start_date:
            return jsonify({"error": "start_date is required (YYYY-MM-DD)"}), 400

        raw_df = fetch_stock_data(symbol, start_date)
        fe_df = add_features(raw_df)

        if fe_df["Target_Next_Close"].isna().all():
            return jsonify({"error": "Not enough data to build next-day target"}), 400

        result = train_and_evaluate_models(fe_df)

        response = {
            "symbol": symbol,
            "start_date": start_date,
            "n_samples": int(len(fe_df.dropna())),
            **result,
        }

        return jsonify(response)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# -------------------------------------------------
# MAIN
# -------------------------------------------------

if __name__ == "__main__":
    app.run(port=5000, debug=True)
