# model.py — LSTM Stock Prediction Logic

import numpy as np
import pandas as pd
import yfinance as yf
import os
import json
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from accuracy import calculate_metrics          # ← NEW (modular, no side effects)
import warnings
warnings.filterwarnings('ignore')

def fetch_and_save_data(ticker, period="2y"):
    """Download stock data and save to CSV file"""
    print(f"📥 Downloading data for {ticker}...")
    
    stock = yf.Ticker(ticker)
    df = stock.history(period=period)
    
    if df.empty:
        raise ValueError(f"No data found for ticker: {ticker}")
    
    # Save to CSV file
    os.makedirs("data", exist_ok=True)
    filepath = f"data/{ticker}_data.csv"
    df.to_csv(filepath)
    print(f"✅ Data saved to {filepath} — {len(df)} rows")
    
    return df, filepath


def prepare_data(df, lookback=90):
    """Prepare data for LSTM — use past 60 days to predict next day"""
    
    # Use only 'Close' price
    close_prices = df[['Close']].values
    
    # Scale data between 0 and 1
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(close_prices)
    
    X, y = [], []
    
    for i in range(lookback, len(scaled_data)):
        X.append(scaled_data[i - lookback:i, 0])  # Past 60 days
        y.append(scaled_data[i, 0])               # Next day price
    
    X, y = np.array(X), np.array(y)
    X = X.reshape(X.shape[0], X.shape[1], 1)  # Reshape for LSTM
    
    return X, y, scaler, close_prices


def build_lstm_model(input_shape):
    """Build the LSTM neural network"""
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(50, return_sequences=False),
        Dropout(0.2),
        Dense(25),
        Dense(1)
    ])
    
    model.compile(optimizer='adam', loss='mean_squared_error')
    print("🧠 LSTM Model built!")
    return model


def train_and_predict(ticker):
    """Full pipeline: download → save → train → predict"""
    
    # 1. Fetch data
    df, filepath = fetch_and_save_data(ticker)
    
    # 2. Prepare data
    lookback = 90
    X, y, scaler, close_prices = prepare_data(df, lookback)
    
    # 3. Split: 80% train, 20% test
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    # 4. Build and train model
    model = build_lstm_model((X_train.shape[1], 1))
    print("🚀 Training LSTM... (this takes ~1-2 minutes)")
    
    model.fit(
        X_train, y_train,
        epochs=20,
        batch_size=32,
        validation_data=(X_test, y_test),
        verbose=0
    )
    print("✅ Training complete!")
    
    # 5. Make predictions
    predictions = model.predict(X_test, verbose=0)
    
    # 6. Reverse scaling to get real prices
    predictions = scaler.inverse_transform(predictions)
    actual = scaler.inverse_transform(y_test.reshape(-1, 1))
    
    # 7. Predict NEXT day price
    last_60_days = close_prices[-lookback:]
    last_60_scaled = scaler.transform(last_60_days)
    next_input = last_60_scaled.reshape(1, lookback, 1)
    next_price = model.predict(next_input, verbose=0)
    next_price = scaler.inverse_transform(next_price)[0][0]
    
    # 8. Prepare dates for graph
    test_dates = df.index[split + lookback:].tolist()
    test_dates = [str(d)[:10] for d in test_dates]

    # 9. ── NEW: calculate accuracy metrics ──────────────────────────────────
    actual_list    = actual.flatten().tolist()
    predicted_list = predictions.flatten().tolist()
    metrics = calculate_metrics(actual_list, predicted_list)
    print(f"📐 MAPE: {metrics['mape']}%  |  R²: {metrics['r2']}  |  Grade: {metrics['grade']}")
    # ────────────────────────────────────────────────────────────────────────
    
    # 10. Save results to JSON file
    results = {
        "ticker": ticker,
        "dates": test_dates[:len(predictions)],
        "actual": actual_list,
        "predicted": predicted_list,
        "next_day_prediction": round(float(next_price), 2),
        "current_price": round(float(close_prices[-1][0]), 2),
        "data_file": filepath,
        "total_rows": len(df),
        "accuracy": metrics,           # ← NEW key added to results
    }
    
    results_path = f"data/{ticker}_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f)
    
    print(f"📊 Results saved to {results_path}")
    print(f"💰 Next Day Predicted Price: ${next_price:.2f}")
    
    return results