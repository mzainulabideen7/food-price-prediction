# Food Price Prediction & Inflation Analysis (Pakistan)

Forecasts monthly retail food prices for Pakistani cities and shows trends in a Streamlit dashboard.

## Run
    pip install -r requirements.txt
    python src/train.py     # trains, compares models, writes outputs/
    streamlit run app.py

## Data
World Food Programme (WFP) Pakistan food prices, distributed via HDX
(data.humdata.org). To update, replace `data/wfp_food_prices_pak.csv`.

## Method
Naive baseline, Linear Regression, Random Forest, XGBoost and SARIMA.
The model for each item is chosen on an earlier 6-month window and then
scored on the final 6 months (MAE, RMSE, MAPE).

## Limitations
Monthly data, five cities. PBS weekly SPI data is not yet included.
