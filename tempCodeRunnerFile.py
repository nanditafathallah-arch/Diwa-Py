import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.stats.diagnostic import acorr_ljungbox

try:
    import pmdarima as pm
    HAS_PMDARIMA = True
except ImportError:
    pm = None
    HAS_PMDARIMA = False

warnings.filterwarnings("ignore")

# 1. Baca data & gunakan SEMUA hari berurutan
df = pd.read_csv("data_harian_gojek_juli_desember_2025 (2).csv")
df["tanggal"] = pd.to_datetime(df["tanggal"])
df = df.sort_values("tanggal").reset_index(drop=True)

y = df["jumlah_ulasan"].astype(float).reset_index(drop=True)
dates = df["tanggal"].reset_index(drop=True)
n_total = len(y)

print(f"Periode seluruh data: {dates.iloc[0].strftime('%Y-%m-%d')} s.d. {dates.iloc[-1].strftime('%Y-%m-%d')} | N = {n_total} hari")
print(y.describe().round(2))

# 2. Visualisasi awal data deret waktu, ACF, dan PACF (seluruh hari)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
axes[0].plot(dates, y, color="#1f77b4", linewidth=1.4)
axes[0].set_title(f"Jumlah Ulasan Harian ({n_total} Hari)")
axes[0].set_xlabel("Tanggal")
axes[0].set_ylabel("Jumlah Ulasan")
axes[0].tick_params(axis="x", rotation=30)

plot_acf(y, lags=21, ax=axes[1])
axes[1].set_title(f"ACF ({n_total} Hari)")

plot_pacf(y, lags=21, ax=axes[2], method="ywm")
axes[2].set_title(f"PACF ({n_total} Hari)")
plt.tight_layout()
plt.show()

# 3. Uji stasioneritas (ADF & KPSS)
print("\n=== Uji Stasioneritas (Seluruh Hari) ===")
adf_lvl = adfuller(y, autolag="AIC")
kpss_lvl = kpss(y, regression="c", nlags="auto")
print(f"ADF Level  -> stat = {adf_lvl[0]:.4f}, p-value = {adf_lvl[1]:.4f}")
print(f"KPSS Level -> stat = {kpss_lvl[0]:.4f}, p-value = {kpss_lvl[1]:.4f}")

dy = y.diff().dropna()
adf_d1 = adfuller(dy, autolag="AIC")
kpss_d1 = kpss(dy, regression="c", nlags="auto")
print(f"ADF d=1    -> stat = {adf_d1[0]:.4f}, p-value = {adf_d1[1]:.4f}")
print(f"KPSS d=1   -> stat = {kpss_d1[0]:.4f}, p-value = {kpss_d1[1]:.4f}")

# 4. Split 80% train / 20% test pada seluruh hari
n_train = int(round(n_total * 0.8))
n_test = n_total - n_train

train = y.iloc[:n_train].reset_index(drop=True)
test = y.iloc[n_train:].reset_index(drop=True)
test_dates = dates.iloc[n_train:].reset_index(drop=True)

print(f"\nSplit Data: Train = {n_train} hari | Test = {n_test} hari ({test_dates.iloc[0].strftime('%Y-%m-%d')} s.d. {test_dates.iloc[-1].strftime('%Y-%m-%d')})")

def eval_metrics(actual, pred):
    a = np.asarray(actual, dtype=float)
    p = np.asarray(pred, dtype=float)
    mae = np.mean(np.abs(a - p))
    rmse = np.sqrt(np.mean((a - p) ** 2))
    mape = np.mean(np.abs((a - p) / a)) * 100
    return mae, rmse, mape

m_arima = ARIMA(train, order=(3, 0, 3)).fit()
m_sarima = SARIMAX(
    train,
    order=(1, 0, 1),
    seasonal_order=(1, 0, 1, 7),
    enforce_stationarity=False,
    enforce_invertibility=False,
).fit(disp=False)
m_ets = ExponentialSmoothing(train, trend="add", seasonal="add", seasonal_periods=7).fit()

m_auto = None
auto_label = "auto_arima (pmdarima tidak terpasang)"
if HAS_PMDARIMA:
    m_auto = pm.auto_arima(
        train,
        seasonal=False,
        stepwise=False,
        approximation=False,
        suppress_warnings=True,
        error_action="ignore",
    )
    auto_label = f"auto_arima {m_auto.order}"

# 5. Evaluasi akurasi data uji & Ljung-Box
print("\n=== Evaluasi Data Uji & Ljung-Box Lag 10 ===")
for name, mod in {
    "ARIMA(3,0,3)": m_arima,
    "SARIMA(1,0,1)(1,0,1,7)": m_sarima,
    "Holt-Winters ETS (add, 7)": m_ets,
}.items():
    pred_test = mod.forecast(steps=len(test))
    mae, rmse, mape = eval_metrics(test, pred_test)
    lb10 = float(acorr_ljungbox(mod.resid.dropna(), lags=[10], return_df=True)["lb_pvalue"].iloc[0])
    print(f"{name:28s} | MAE={mae:6.2f} | RMSE={rmse:6.2f} | MAPE={mape:6.2f}% | LB10_p={lb10:.4f}")

if m_auto is not None:
    pred_auto = m_auto.predict(n_periods=len(test))
    mae_a, rmse_a, mape_a = eval_metrics(test, pred_auto)
    lb10_a = float(acorr_ljungbox(pd.Series(m_auto.resid()).dropna(), lags=[10], return_df=True)["lb_pvalue"].iloc[0])
    print(f"{auto_label:28s} | MAE={mae_a:6.2f} | RMSE={rmse_a:6.2f} | MAPE={mape_a:6.2f}% | LB10_p={lb10_a:.4f}")

print("\n=== Ringkasan & Uji Ljung-Box Residual Model Utama: ARIMA(3,0,3) ===")
print(m_arima.summary())
print(acorr_ljungbox(m_arima.resid.dropna(), lags=[5, 10, 15, 20], return_df=True))

# Panel diagnostik residual 3-grafik
res = m_arima.resid.dropna()
fig = plt.figure(figsize=(11, 5.5))
gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1])

ax_top = fig.add_subplot(gs[0, :])
ax_top.plot(np.arange(1, len(res) + 1), res.values, marker="o", markersize=3, linewidth=1.0, color="#222222")
ax_top.axhline(0, color="#888888", linestyle="--", linewidth=0.9)
ax_top.set_title("Residuals from ARIMA(3,0,3) with non-zero mean (Train)")
ax_top.set_xlabel("Observasi ke-")
ax_top.set_ylabel("Residuals")

ax_acf = fig.add_subplot(gs[1, 0])
plot_acf(res, lags=21, ax=ax_acf, zero=False)
ax_acf.set_title("ACF Residuals")
ax_acf.set_xlabel("Lag")

ax_hist = fig.add_subplot(gs[1, 1])
ax_hist.hist(res.values, bins=20, color="#555555", edgecolor="white", alpha=0.9)
ax_hist.set_title("Histogram Residuals")
ax_hist.set_xlabel("residuals")
ax_hist.set_ylabel("count")

plt.tight_layout()
plt.show()

# Plot evaluasi data uji
fc_test_best = m_arima.forecast(steps=len(test)).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(10.5, 4.2))
ax.plot(dates.iloc[:n_train], train, label=f"Data Latih ({n_train} hari)", color="#444444")
ax.plot(test_dates, test, label=f"Data Uji Aktual ({n_test} hari)", color="#d62728", linewidth=1.8)
ax.plot(test_dates, fc_test_best, label="Ramalan ARIMA(3,0,3)", color="#1f77b4", linewidth=2, linestyle="--")
ax.set_title(f"Evaluasi Peramalan ARIMA(3,0,3) pada {n_test} Data Uji")
ax.set_xlabel("Tanggal")
ax.set_ylabel("Jumlah Ulasan")
ax.legend()
ax.tick_params(axis="x", rotation=25)
plt.tight_layout()
plt.show()

# 6. Fit ulang pada SELURUH hari & peramalan 7 hari ke depan
m_full = ARIMA(y, order=(3, 0, 3)).fit()
fc7 = m_full.get_forecast(steps=7).summary_frame()
future_dates = pd.date_range(dates.iloc[-1] + pd.Timedelta(days=1), periods=7, freq="D")
fc7.index = future_dates.strftime("%Y-%m-%d")

print("\n=== Peramalan 7 Hari ke Depan (ARIMA(3,0,3) - Seluruh Hari) ===")
print(fc7[["mean", "mean_ci_lower", "mean_ci_upper"]].round(2))

if HAS_PMDARIMA:
    m_auto_full = pm.auto_arima(
        y,
        seasonal=False,
        stepwise=False,
        approximation=False,
        suppress_warnings=True,
        error_action="ignore",
    )
    fc7_auto, ci7_auto = m_auto_full.predict(n_periods=7, return_conf_int=True, alpha=0.05)
    df_auto_fc7 = pd.DataFrame({
        "auto_mean": np.round(fc7_auto, 2),
        "auto_ci_lower": np.round(ci7_auto[:, 0], 2),
        "auto_ci_upper": np.round(ci7_auto[:, 1], 2),
    }, index=future_dates.strftime("%Y-%m-%d"))
    print(f"\n=== Peramalan 7 Hari ke Depan (pmdarima {m_auto_full.order} - Seluruh Hari) ===")
    print(df_auto_fc7)

fig, ax = plt.subplots(figsize=(10.5, 4.2))
ax.plot(dates.iloc[-30:], y.iloc[-30:], label="30 Hari Terakhir Aktual", color="#333333")
ax.plot(future_dates, fc7["mean"].values, label="Ramalan 7 Hari ke Depan", color="#1f77b4", marker="o", linewidth=2)
ax.fill_between(future_dates, fc7["mean_ci_lower"].values, fc7["mean_ci_upper"].values,
                color="#1f77b4", alpha=0.18, label="Interval Kepercayaan 95%")
ax.set_title(f"Peramalan 7 Hari ke Depan - ARIMA(3,0,3) ({n_total} Hari)")
ax.set_xlabel("Tanggal")
ax.set_ylabel("Jumlah Ulasan")
ax.legend()
ax.tick_params(axis="x", rotation=25)
plt.tight_layout()
plt.show()