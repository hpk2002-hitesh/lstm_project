# app.py — Flask Web Application

from flask import Flask, render_template, request, jsonify
from model import train_and_predict
import json
import os

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        ticker = data.get("ticker", "").upper().strip()
        
        if not ticker:
            return jsonify({"error": "Please enter a stock ticker!"}), 400
        
        # Run LSTM prediction
        results = train_and_predict(ticker)
        
        return jsonify(results)
    
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"Something went wrong: {str(e)}"}), 500

@app.route("/history/<ticker>")
def get_history(ticker):
    """Load previously saved results"""
    filepath = f"data/{ticker.upper()}_results.json"
    if os.path.exists(filepath):
        with open(filepath) as f:
            return jsonify(json.load(f))
    return jsonify({"error": "No saved data found"}), 404

if __name__ == "__main__":
    print("🌐 Starting Stock Prediction Web App...")
    print("📱 Open your browser: http://127.0.0.1:5000")
    app.run(debug=True)