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

warnings.filterwarnings("ignore")

# 1. Baca data & gunakan SEMUA titik berurutan pada variabel utama (rating_rata_rata)
df = pd.read_csv("data_harian_gojek_juli_desember_2025 (2).csv")
df["tanggal"] = pd.to_datetime(df["tanggal"])
df = df.sort_values("tanggal").reset_index(drop=True)

target_col = "rating_rata_rata" if "rating_rata_rata" in df.columns else [c for c in df.columns if "rating" in c.lower()][0]
y = df[target_col].astype(float).reset_index(drop=True)
dates = df["tanggal"].reset_index(drop=True)
n_total = len(y)

print(f"Variabel Analisis: {target_col}")
print(f"Periode seluruh data: {dates.iloc[0].strftime('%Y-%m-%d')} s.d. {dates.iloc[-1].strftime('%Y-%m-%d')} | N = {n_total} hari")
print(y.describe().round(4))

# 2. Plot data deret waktu, ACF, dan PACF (semua titik)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
axes[0].plot(dates, y, color="#1f77b4", linewidth=1.4)
axes[0].set_title(f"Rata-rata Rating Harian ({n_total} Hari)")
axes[0].set_xlabel("Tanggal")
axes[0].set_ylabel("Rata-rata Rating")
axes[0].tick_params(axis="x", rotation=30)

plot_acf(y, lags=21, ax=axes[1])
axes[1].set_title(f"ACF ({n_total} Hari)")

plot_pacf(y, lags=21, ax=axes[2], method="ywm")
axes[2].set_title(f"PACF ({n_total} Hari)")
plt.tight_layout()
plt.show()

# 3. Uji stasioneritas (ADF & KPSS) pada level dan differencing d = 1
print("\n=== Uji Stasioneritas (Semua Titik) ===")
adf_lvl = adfuller(y, autolag="AIC")
kpss_lvl = kpss(y, regression="c", nlags="auto")
print(f"ADF Level  -> stat = {adf_lvl[0]:.4f}, p-value = {adf_lvl[1]:.4f}")
print(f"KPSS Level -> stat = {kpss_lvl[0]:.4f}, p-value = {kpss_lvl[1]:.4f}")

dy = y.diff().dropna()
adf_d1 = adfuller(dy, autolag="AIC")
kpss_d1 = kpss(dy, regression="c", nlags="auto")
print(f"ADF d=1    -> stat = {adf_d1[0]:.4f}, p-value = {adf_d1[1]:.4f}")
print(f"KPSS d=1   -> stat = {kpss_d1[0]:.4f}, p-value = {kpss_d1[1]:.4f}")

# Penentuan orde differencing (d) berdasarkan hasil uji stasioneritas
d_opt = 0 if (adf_lvl[1] < 0.05 and kpss_lvl[1] >= 0.05) else 1
print(f"Orde differencing terpilih (d): {d_opt}")

# 4. Split 80% train / 20% test pada semua titik
n_train = int(round(n_total * 0.8))
n_test = n_total - n_train

train = y.iloc[:n_train].reset_index(drop=True)
test = y.iloc[n_train:].reset_index(drop=True)
train_dates = dates.iloc[:n_train].reset_index(drop=True)
test_dates = dates.iloc[n_train:].reset_index(drop=True)

print(f"\nSplit Data: Train = {n_train} hari | Test = {n_test} hari ({test_dates.iloc[0].strftime('%Y-%m-%d')} s.d. {test_dates.iloc[-1].strftime('%Y-%m-%d')})")

# 4a. Seleksi otomatis model ARIMA(p, d, q) terbaik berdasarkan AIC terkecil (tanpa pmdarima)
candidates = []
for p in range(0, 5):
    for q in range(0, 5):
        if p == 0 and d_opt == 0 and q == 0:
            continue
        try:
            mod = ARIMA(train, order=(p, d_opt, q)).fit()
            if not np.isfinite(mod.aic):
                continue
            res_clean = mod.resid.iloc[d_opt:].dropna()
            lb10_p = float(acorr_ljungbox(res_clean, lags=[10], return_df=True)["lb_pvalue"].iloc[0])
            candidates.append({
                "order": (p, d_opt, q),
                "AIC": mod.aic,
                "BIC": mod.bic,
                "LB10_p": lb10_p,
                "model": mod,
            })
        except Exception:
            continue

candidates_df = pd.DataFrame([{k: v for k, v in c.items() if k != "model"} for c in candidates]).sort_values("AIC").reset_index(drop=True)
print("\n=== Top 5 Kandidat Model ARIMA (Berdasarkan AIC Terkecil) ===")
print(candidates_df.head(5).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# Pilih model terbaik dengan residual white noise (LB10_p > 0.05), atau AIC terkecil
valid_candidates = [c for c in sorted(candidates, key=lambda x: x["AIC"]) if c["LB10_p"] > 0.05]
best_entry = valid_candidates[0] if valid_candidates else sorted(candidates, key=lambda x: x["AIC"])[0]
best_order = best_entry["order"]
model_train = best_entry["model"]
best_label = f"ARIMA{best_order}"

# Model pembanding (benchmark)
m_sarima = SARIMAX(
    train,
    order=(1, d_opt, 1),
    seasonal_order=(1, 0, 1, 7),
    enforce_stationarity=False,
    enforce_invertibility=False,
).fit(disp=False)
m_ets = ExponentialSmoothing(train, trend="add", seasonal="add", seasonal_periods=7).fit()

def eval_metrics(actual, pred):
    a = np.asarray(actual, dtype=float)
    p = np.asarray(pred, dtype=float)
    mae = np.mean(np.abs(a - p))
    rmse = np.sqrt(np.mean((a - p) ** 2))
    mape = np.mean(np.abs((a - p) / a)) * 100
    return mae, rmse, mape

print("\n=== Evaluasi Data Uji & Ljung-Box Lag 10 ===")
for name, mod, d_trim in [
    (best_label, model_train, d_opt),
    (f"SARIMA(1,{d_opt},1)(1,0,1,7)", m_sarima, d_opt),
    ("Holt-Winters ETS (add, 7)", m_ets, 0),
]:
    pred_t = mod.forecast(steps=len(test))
    mae_m, rmse_m, mape_m = eval_metrics(test, pred_t)
    res_m = pd.Series(mod.resid).iloc[d_trim:].dropna()
    lb10_m = float(acorr_ljungbox(res_m, lags=[10], return_df=True)["lb_pvalue"].iloc[0])
    print(f"{name:28s} | MAE={mae_m:7.4f} | RMSE={rmse_m:7.4f} | MAPE={mape_m:6.2f}% | LB10_p={lb10_m:.4f}")

print(f"\n=== Ringkasan Model Utama: {best_label} ===")
print(model_train.summary())
res = model_train.resid.iloc[d_opt:].dropna()
print("\nUji Ljung-Box Residual:")
print(acorr_ljungbox(res, lags=[5, 10, 15, 20], return_df=True))

# 4b. Panel diagnostik residual 3-grafik (plot residual, ACF residual, histogram)
fig = plt.figure(figsize=(11, 5.5))
gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1])

ax_top = fig.add_subplot(gs[0, :])
ax_top.plot(np.arange(1, len(res) + 1), res.values, marker="o", markersize=3, linewidth=1.0, color="#222222")
ax_top.axhline(0, color="#888888", linestyle="--", linewidth=0.9)
ax_top.set_title(f"Residuals from {best_label}")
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

# 5. Akurasi pada data uji (MAE, RMSE, MAPE)
pred_test = model_train.forecast(steps=len(test)).reset_index(drop=True)
mae, rmse, mape = eval_metrics(test, pred_test)
print(f"\nAkurasi Data Uji ({n_test} hari) -> MAE: {mae:.4f} | RMSE: {rmse:.4f} | MAPE: {mape:.2f}%")

# 5b. Plot evaluasi peramalan pada data uji (semua titik)
fig, ax = plt.subplots(figsize=(10.5, 4.2))
ax.plot(train_dates, train, label=f"Data Latih ({n_train} hari)", color="#444444", linewidth=1.4)
ax.plot(test_dates, test, label=f"Data Uji Aktual ({n_test} hari)", color="#d62728", linewidth=1.8)
ax.plot(test_dates, pred_test, label=f"Ramalan {best_label}", color="#1f77b4", linewidth=2, linestyle="--")
ax.set_title(f"Evaluasi Peramalan {best_label} pada {n_test} Data Uji")
ax.set_xlabel("Tanggal")
ax.set_ylabel("Rata-rata Rating")
ax.legend()
ax.tick_params(axis="x", rotation=35)
plt.tight_layout()
plt.show()

# 6. Fit ulang pada SEMUA titik & ramalkan 7 hari ke depan
model_full = ARIMA(y, order=best_order).fit()
fc7 = model_full.get_forecast(steps=7).summary_frame()
future_dates = pd.date_range(dates.iloc[-1] + pd.Timedelta(days=1), periods=7, freq="D")
fc7.index = future_dates.strftime("%Y-%m-%d")
print(f"\nPeramalan 7 Hari ke Depan ({best_label} - Semua Titik):")
print(fc7[["mean", "mean_ci_lower", "mean_ci_upper"]].round(4))