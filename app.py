from flask import Flask, render_template
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
import numpy as np
import os

app = Flask(__name__)

# -------------------------------
# Load dataset
# -------------------------------
# Use os.path.join for better cross-platform compatibility and relative paths
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "full_grouped.csv")
df = pd.read_csv(DATA_PATH)
df["Date"] = pd.to_datetime(df["Date"])

# Ensure static directory exists for saving images
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(STATIC_DIR, exist_ok=True)

# -------------------------------
# Home route: time series
# -------------------------------
@app.route("/")
def home():
    plt.figure(figsize=(10,5))
    daily = df.groupby("Date")[["Confirmed", "Deaths"]].sum()

    sns.lineplot(data=daily)
    plt.title("Évolution des cas & décès")
    plt.tight_layout()
    # Save to static directory
    plt.savefig(os.path.join(STATIC_DIR, "ts.png"))
    plt.close()

    # Render template by name, not full path
    return render_template("home.html")
 
# -------------------------------
# Regions comparison
# -------------------------------
@app.route("/regions")
def regions():
    region_sum = df.groupby("Country/Region")[["Confirmed", "Deaths"]].sum().sort_values("Confirmed", ascending=False).head(10)

    plt.figure(figsize=(10,5))
    sns.barplot(x=region_sum.index, y=region_sum["Confirmed"])
    plt.xticks(rotation=45)
    plt.title("Top 10 régions — cas confirmés")
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR, "regions.png"))
    plt.close()

    return render_template("regions.html")

# -------------------------------
# Simple forecast using Linear Regression
# -------------------------------
@app.route("/forecast")
def forecast():
    forecast_df = df.groupby("Date")["Confirmed"].sum().reset_index()

    forecast_df["day"] = np.arange(len(forecast_df)).reshape(-1, 1)
    model = LinearRegression()
    model.fit(forecast_df[["day"]], forecast_df["Confirmed"])

    next_days = np.array([[len(forecast_df) + i] for i in range(7)])
    predictions = model.predict(next_days)

    plt.figure(figsize=(10,5))
    plt.plot(forecast_df["Date"], forecast_df["Confirmed"], label="Réel")
    future_dates = pd.date_range(start=forecast_df["Date"].max(), periods=7)
    plt.plot(future_dates, predictions, label="Prévision", linestyle="--")
    plt.legend()
    plt.title("Prévision simple (7 jours)")
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR, "forecast.png"))
    plt.close()

    return render_template("forecast.html")

if __name__ == "__main__":
    app.run(debug=True)
