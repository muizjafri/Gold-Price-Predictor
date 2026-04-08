
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# 1. Load
df = pd.read_csv('chart_20260408T204419.csv')         
df['Date'] = pd.to_datetime(df['Date'], format='%m/%d/%Y')
df = df.sort_values('Date').reset_index(drop=True)
df.rename(columns={'Value': 'Close'}, inplace=True)

print("Dataset shape:", df.shape)
print(df.head())

# ── 2. Feature Engineering

df['Year']      = df['Date'].dt.year
df['Month']     = df['Date'].dt.month
df['Month_Num'] = np.arange(len(df))          # monotonic time index

# equivalent to Open/High/Low in the stock article
df['Lag_1']  = df['Close'].shift(1)   # previous month
df['Lag_3']  = df['Close'].shift(3)   # 3 months ago
df['Lag_6']  = df['Close'].shift(6)   # 6 months ago
df['Lag_12'] = df['Close'].shift(12)  # 1 year ago

# Rolling statistics
df['Roll_3_mean']  = df['Close'].shift(1).rolling(3).mean()
df['Roll_6_mean']  = df['Close'].shift(1).rolling(6).mean()
df['Roll_12_mean'] = df['Close'].shift(1).rolling(12).mean()
df['Roll_12_std']  = df['Close'].shift(1).rolling(12).std()

df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)

# 3. Correlation Analysis
features = ['Month_Num','Year','Month','Lag_1','Lag_3','Lag_6','Lag_12',
            'Roll_3_mean','Roll_6_mean','Roll_12_mean','Roll_12_std']

print("\nCorrelation with Close price:")
print(df[features + ['Close']].corr()['Close'].sort_values(ascending=False))

# ── 4. Prepare X, y — Chronological Train/Test Split (80/20)
X = df[features]
y = df['Close']

split      = int(len(df) * 0.8)
X_train    = X.iloc[:split]
X_test     = X.iloc[split:]
y_train    = y.iloc[:split]
y_test     = y.iloc[split:]
dates_test = df['Date'].iloc[split:]

print(f"\nTraining samples: {len(X_train)} | Test samples: {len(X_test)}")

# ── 5. Decision Tree Regressor (same algorithm as article) ────────────────────
model = DecisionTreeRegressor(max_depth=8, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# 6. Evaluate 
mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)

print(f"\nModel Performance:")
print(f"  MAE:  ${mae:,.2f}")
print(f"  RMSE: ${rmse:,.2f}")
print(f"  R²:   {r2:.4f}")

# ── 7. Forecast Next 12 Months
future_rows  = []
history_close = list(df['Close'].values)
last_month_num = df['Month_Num'].iloc[-1]
last_date      = df['Date'].iloc[-1]

for i in range(12):
    next_date      = last_date + pd.DateOffset(months=i+1)
    next_month_num = last_month_num + i + 1
    row = {
        'Month_Num':    next_month_num,
        'Year':         next_date.year,
        'Month':        next_date.month,
        'Lag_1':        history_close[-1],
        'Lag_3':        history_close[-3],
        'Lag_6':        history_close[-6],
        'Lag_12':       history_close[-12],
        'Roll_3_mean':  np.mean(history_close[-3:]),
        'Roll_6_mean':  np.mean(history_close[-6:]),
        'Roll_12_mean': np.mean(history_close[-12:]),
        'Roll_12_std':  np.std(history_close[-12:]),
    }
    pred = model.predict(pd.DataFrame([row]))[0]
    future_rows.append({'Date': next_date, 'Predicted': pred})
    history_close.append(pred)

future_df = pd.DataFrame(future_rows)
print("\n12-Month Gold Price Forecast:")
print(future_df.to_string(index=False))

#  8. Visualize 
fig, axes = plt.subplots(3, 1, figsize=(14, 14))
fig.suptitle('Gold Price Prediction with Machine Learning', fontsize=14, fontweight='bold')

# Panel 1: Full history
axes[0].plot(df['Date'], df['Close'], color='goldenrod', linewidth=1)
axes[0].set_title('100-Year Gold Price History')
axes[0].set_ylabel('Price (USD/oz)')
axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x:,.0f}'))

# Panel 2: Actual vs Predicted
axes[1].plot(dates_test, y_test.values, label='Actual',    color='goldenrod', linewidth=1.5)
axes[1].plot(dates_test, y_pred,        label='Predicted', color='steelblue', linewidth=1.5, linestyle='--')
axes[1].set_title('Actual vs Predicted (Test Set)')
axes[1].set_ylabel('Price (USD/oz)')
axes[1].legend()
axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x:,.0f}'))

# Panel 3: 12-month forecast
recent = df[df['Date'] >= '2023-01-01']
axes[2].plot(recent['Date'],     recent['Close'],        color='goldenrod', label='Historical')
axes[2].plot(future_df['Date'], future_df['Predicted'], color='orange',
             linestyle='--', marker='o', markersize=4, label='Forecast')
axes[2].axvline(df['Date'].iloc[-1], color='gray', linestyle=':')
axes[2].set_title('12-Month Gold Price Forecast')
axes[2].set_ylabel('Price (USD/oz)')
axes[2].legend()
axes[2].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x:,.0f}'))

plt.tight_layout()
plt.savefig('gold_price_prediction.png', dpi=150, bbox_inches='tight')
plt.show()
print("\nDone! Chart saved to gold_price_prediction.png")
