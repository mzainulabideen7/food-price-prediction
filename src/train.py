"""Compare models with chronological splits and save 6-month forecasts."""
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor
from data import ROOT, load_prices, series_dict

warnings.filterwarnings("ignore")
H = 6  # forecast horizon (months)

# ML models predict the monthly log change, so they can go beyond old price levels.
def features(changes, month, item_id, city_id):
    return [changes[-1], changes[-2], changes[-3], changes[-12],
            np.mean(changes[-3:]), np.mean(changes[-12:]), month, item_id, city_id]

def forecast_ml(model, train, ids):
    X, y = [], []
    for key, s in train.items():
        d = np.diff(np.log(s.values))
        for t in range(12, len(d)):
            X.append(features(d[:t], s.index[t + 1].month, *ids[key]))
            y.append(d[t])
    model.fit(np.array(X), np.array(y))
    preds = {}
    for key, s in train.items():
        d, price, date, out = list(np.diff(np.log(s.values))), s.iloc[-1], s.index[-1], []
        for _ in range(H):
            date += pd.DateOffset(months=1)
            step = float(model.predict(np.array([features(d, date.month, *ids[key])]))[0])
            d.append(step)
            price *= np.exp(step)
            out.append(price)
        preds[key] = np.array(out)
    return preds

def forecast_sarima(train):
    preds = {}
    for key, s in train.items():
        fit = SARIMAX(np.log(s), order=(1, 1, 1), seasonal_order=(1, 0, 0, 12)).fit(disp=False)
        preds[key] = np.exp(fit.forecast(H).values)
    return preds

def all_models(train, ids):
    return {
        "Naive (last price)": {k: np.repeat(s.iloc[-1], H) for k, s in train.items()},
        "Linear Regression": forecast_ml(LinearRegression(), train, ids),
        "Random Forest": forecast_ml(RandomForestRegressor(n_estimators=200, min_samples_leaf=10, random_state=42), train, ids),
        "XGBoost": forecast_ml(XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.03, random_state=42), train, ids),
        "SARIMA": forecast_sarima(train),
    }

def evaluate(series, ids, holdout):
    """Train on data before the holdout point, score the next H months."""
    train = {k: s.iloc[:-holdout] for k, s in series.items()}
    rows = []
    for name, preds in all_models(train, ids).items():
        for (item, city), p in preds.items():
            s = series[(item, city)]
            actual = s.iloc[len(s) - holdout:].iloc[:H].values
            err = actual - p
            rows.append([name, item, city, np.abs(err).mean(), np.sqrt((err ** 2).mean()),
                         np.abs(err / actual).mean() * 100])
    return pd.DataFrame(rows, columns=["model", "commodity", "city", "MAE", "RMSE", "MAPE"])

def main():
    series = series_dict(load_prices())
    items = sorted({k[0] for k in series})
    cities = sorted({k[1] for k in series})
    ids = {k: (items.index(k[0]), cities.index(k[1])) for k in series}

    valid = evaluate(series, ids, holdout=2 * H)  # used to choose the model
    test = evaluate(series, ids, holdout=H)       # untouched, used to report accuracy
    best = valid.groupby(["commodity", "model"]).MAPE.mean().groupby("commodity").idxmin()
    best = {item: pair[1] for item, pair in best.items()}

    final = all_models(series, ids)
    rows = []
    for (item, city), s in series.items():
        dates = pd.date_range(s.index[-1], periods=H + 1, freq="MS")[1:]
        for d, p in zip(dates, final[best[item]][(item, city)]):
            rows.append([d.date(), item, city, best[item], round(float(p), 2)])

    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows, columns=["date", "commodity", "city", "model", "price"]).to_csv(out / "forecasts.csv", index=False)
    test["selected"] = test.model == test.commodity.map(best)
    test.to_csv(out / "metrics.csv", index=False)
    print("Average test error by model:\n", test.groupby("model")[["MAE", "RMSE", "MAPE"]].mean().round(2))
    print("\nSelected model per item:", best)
    print("Selected-model test MAPE: %.2f%%" % test[test.selected].MAPE.mean())

if __name__ == "__main__":
    main()
