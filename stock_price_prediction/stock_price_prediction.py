import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Download stock data
stock = yf.download("AAPL", start="2018-01-01", end="2024-01-01")

# Features and target
X = stock[['Open', 'High', 'Low', 'Volume']]
y = stock['Close']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Plot
plt.figure(figsize=(10,5))
plt.plot(y_test.values[:50], label="Actual Price")
plt.plot(y_pred[:50], label="Predicted Price")
plt.legend()
plt.title("Stock Price Prediction")
plt.show()
