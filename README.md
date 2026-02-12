# Stock Forecasting with AI — Time Series + ML + Deep Learning

End-to-end notebook project that explores **stock price forecasting** using multiple modeling approaches, from classical time-series to machine learning and deep learning.

This repo is built around the notebook: **`Stock_Forecasting.ipynb`**.

📌 Related write-up (project article):  
https://www.linkedin.com/pulse/forecasting-stock-prices-ai-deep-dive-machine-time-aashiv-b4oye/?trackingId=GSXqPFmvR0n7NEyXon4C6g%3D%3D

---

## What this project does
- Downloads historical market data (Open/High/Low/Close/Volume) using **yfinance**
- Performs exploratory analysis (including **correlation heatmaps**)
- Builds and evaluates multiple forecasting models using different feature sets (e.g., Close-only, Close+Volume, normalized variants)
- Compares model performance and discusses tradeoffs in accuracy vs complexity

---

## Models implemented
The notebook includes experiments with:

- **ARIMA** (classical time-series)
- **Prophet** (trend/seasonality forecasting)
- **XGBoost** (supervised ML on engineered features)
- **LSTM** (deep learning sequence modeling with TensorFlow/Keras)

> Exact configurations (lookback windows, transforms, train/test splits, etc.) are documented inside the notebook.

---

## Tech stack
- Python
- pandas, numpy
- yfinance, pandas_datareader
- statsmodels (ARIMA)
- prophet
- xgboost
- tensorflow / keras (LSTM)
- plotly (visuals)

---
