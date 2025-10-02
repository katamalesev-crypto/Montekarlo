# Montekarlo
# Simple financial data analysis (student-style demo)
# Uses: yfinance (Yahoo Finance), pandas, numpy, matplotlib
#
# How to run:
#   pip install yfinance pandas numpy matplotlib
#   python fin_analysis_student.py
#
# Output: plots and CSV files saved in the "output/" folder.

import os
import sys

# Try to import yfinance, install if missing
try:
    import yfinance as yf
except ImportError:
    print("yfinance is not installed. Trying to install...")
    try:
        import subprocess, sys as _sys
        subprocess.check_call([_sys.executable, "-m", "pip", "install", "yfinance", "--quiet"])
        import yfinance as yf
        print("OK, yfinance installed.")
    except Exception as e:
        print("Could not install yfinance. Please install manually: pip install yfinance")
        print(e)
        sys.exit(1)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# settings
STOCKS = ["AAPL", "MSFT", "TSLA"]
CRYPTO = "BTC-USD"   # popular crypto (Bitcoin)
TICKERS = STOCKS + [CRYPTO]

PERIOD = "2y"        # 2 years of data
INTERVAL = "1d"      # daily
RISK_FREE = 0.0      # assume 0% risk-free rate (student simplification)

# output folders
OUT_DIR = "output"
PLOT_DIR = os.path.join(OUT_DIR, "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

def max_drawdown(series: pd.Series) -> float:
    """Compute maximum drawdown from a price series."""
    running_max = series.cummax()
    drawdown = series / running_max - 1.0
    return float(drawdown.min())

def analyze_ticker(ticker: str) -> dict:
    print(f"\n>>> Downloading data for: {ticker}")
    df = yf.download(ticker, period=PERIOD, interval=INTERVAL, auto_adjust=True, progress=False)
    if df.empty:
        print(f"Warning: no data for {ticker}. Skipping.")
        return {}

    # Calculate returns and moving averages
    df["Return"] = df["Close"].pct_change()
    df["MA20"] = df["Close"].rolling(20).mean()
    df["MA50"] = df["Close"].rolling(50).mean()

    # Annualized volatility
    vol_ann = df["Return"].std(skipna=True) * np.sqrt(252)

    # Annualized mean return
    mean_ret_daily = df["Return"].mean(skipna=True)
    mean_ret_ann = mean_ret_daily * 252

    # Sharpe ratio
    sharpe = np.nan
    if vol_ann and not np.isnan(vol_ann) and vol_ann != 0:
        sharpe = (mean_ret_ann - RISK_FREE) / vol_ann

    # Max drawdown
    mdd = max_drawdown(df["Close"])

    # === Plots ===
    # 1) Price with moving averages
    plt.figure()
    plt.plot(df.index, df["Close"], label="Close Price")
    plt.plot(df.index, df["MA20"], label="MA20")
    plt.plot(df.index, df["MA50"], label="MA50")
    plt.title(f"{ticker} - Price & Moving Averages")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    price_path = os.path.join(PLOT_DIR, f"{ticker}_price_ma.png")
    plt.tight_layout()
    plt.savefig(price_path, dpi=150)
    plt.close()
    print(f"Saved plot: {price_path}")

    # 2) Volume
    plt.figure()
    plt.plot(df.index, df["Volume"], label="Volume")
    plt.title(f"{ticker} - Volume")
    plt.xlabel("Date")
    plt.ylabel("Volume")
    plt.legend()
    vol_path = os.path.join(PLOT_DIR, f"{ticker}_volume.png")
    plt.tight_layout()
    plt.savefig(vol_path, dpi=150)
    plt.close()
    print(f"Saved plot: {vol_path}")

    # Save CSV data
    csv_path = os.path.join(OUT_DIR, f"{ticker}_data.csv")
    df.to_csv(csv_path)
    print(f"Saved CSV: {csv_path}")

    return {
        "Ticker": ticker,
        "Mean Annual Return": mean_ret_ann,
        "Volatility (ann.)": vol_ann,
        "Sharpe (rf=0%)": sharpe,
        "Max Drawdown": mdd
    }

def main():
    print("=== Simple analysis: stocks + Bitcoin (BTC-USD) ===")
    print(f"Period: {PERIOD}, Interval: {INTERVAL}\n")

    results = []
    for t in TICKERS:
        res = analyze_ticker(t)
        if res:
            results.append(res)

    if not results:
        print("No results :(")
        return

    # Create summary table
    results_df = pd.DataFrame(results)
    if "Sharpe (rf=0%)" in results_df.columns:
        results_df = results_df.sort_values(by="Sharpe (rf=0%)", ascending=False)

    # Save summary
    os.makedirs(OUT_DIR, exist_ok=True)
    summary_csv = os.path.join(OUT_DIR, "summary_stats.csv")
    results_df.to_csv(summary_csv, index=False)
    print("\n=== Summary Statistics ===")
    print(results_df.to_string(index=False))
    print(f"\nSaved summary: {summary_csv}")
    print(f"All plots are in: {PLOT_DIR}")

if __name__ == "__main__":
    main()
