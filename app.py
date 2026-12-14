import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(str(Path(__file__).parent / "src"))
from data import ROOT, load_prices

st.set_page_config(page_title="Pakistan Food Price Prediction", layout="wide")
df = st.cache_data(load_prices)()
fc = pd.read_csv(ROOT / "outputs" / "forecasts.csv", parse_dates=["date"])
metrics = pd.read_csv(ROOT / "outputs" / "metrics.csv")

st.title("Food Price Prediction & Inflation Analysis — Pakistan")
item = st.sidebar.selectbox("Food item", sorted(fc.commodity.unique()))
city = st.sidebar.selectbox("City", sorted(fc[fc.commodity == item].city.unique()))

hist = df[(df.commodity == item) & (df.market == city)].sort_values("date")
pred = fc[(fc.commodity == item) & (fc.city == city)]
unit = hist.unit.iloc[0]

t1, t2, t3, t4 = st.tabs(["Forecast", "City comparison", "Inflation", "Model accuracy"])
with t1:
    a, b = st.columns(2)
    a.metric(f"Latest ({hist.date.iloc[-1]:%b %Y})", f"Rs {hist.price.iloc[-1]:,.0f} / {unit}")
    b.metric(f"Forecast ({pred.date.iloc[-1]:%b %Y})", f"Rs {pred.price.iloc[-1]:,.0f} / {unit}",
             f"{(pred.price.iloc[-1] / hist.price.iloc[-1] - 1) * 100:+.1f}%", delta_color="inverse")
    both = pd.concat([hist[["date", "price"]].assign(type="Actual"),
                      pred[["date", "price"]].assign(type="Forecast")])
    st.plotly_chart(px.line(both, x="date", y="price", color="type"))
    st.dataframe(pred[["date", "price", "model"]], hide_index=True)
    st.caption("Forecasts are estimates, not guaranteed market prices.")
with t2:
    d = df[df.commodity == item]
    st.plotly_chart(px.line(d, x="date", y="price", color="market", title=f"{item} (Rs per {unit})"))
    st.plotly_chart(px.bar(d[d.date == d.date.max()], x="market", y="price", title="Latest price by city"))
with t3:
    wide = df.groupby(["date", "commodity"]).price.mean().unstack().asfreq("MS")
    yoy = wide.pct_change(12, fill_method=None) * 100
    st.subheader("Year-on-year price change (%)")
    st.plotly_chart(px.line(yoy[item].dropna(), title=item))
    basket = yoy[yoy.count(axis=1) >= 8].mean(axis=1)
    st.plotly_chart(px.line(basket, title="Simple food basket average (not official CPI)"))
with t4:
    m = metrics[metrics.commodity == item]
    st.dataframe(m.groupby("model")[["MAE", "RMSE", "MAPE"]].mean().sort_values("MAPE").round(2))
    st.caption("6-month chronological test. MAE/RMSE in rupees, MAPE in %.")
