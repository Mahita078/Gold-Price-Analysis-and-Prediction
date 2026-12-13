# Gold Price Analysis and Prediction — DMT Project

A Streamlit dashboard for historical gold-price analysis, data mining and machine-learning forecasting.

## Technology
- Python
- Pandas and NumPy
- Matplotlib
- Scikit-learn (Random Forest and HistGradientBoosting)
- Streamlit

## Features
1. Gold price overview and historical trend chart
2. Monthly average and daily return analysis
3. Descriptive statistics and correlation matrix
4. Moving averages and volatility indicators
5. Chronological train/test model comparison (MAE and RMSE)
6. Forecast generation and CSV download
7. Upload your own gold-price CSV

## Dataset
`data/gold_prices_sample.csv` is a generated sample dataset for testing the application. It is **not actual historical market data**. For academic results, replace it with your verified `XAU_1d_data.csv` dataset. CSV should contain a date column (`Date`) and a closing-price column (`Close`); Open, High, Low and Volume are optional.

## Run on Windows
1. Install Python 3.10 or later.
2. Extract the ZIP.
3. Open Command Prompt in the extracted project folder.
4. Create a virtual environment:
   `python -m venv venv`
5. Activate it:
   `venv\\Scripts\\activate`
6. Install packages:
   `pip install -r requirements.txt`
7. Run:
   `streamlit run app.py`
8. Browser opens at `http://localhost:8501`.

## Use your own dataset
- Put `XAU_1d_data.csv` in the `data` folder and rename it to `gold_prices_sample.csv`, OR
- Start the app and upload the CSV from the sidebar.
- Ensure there are at least 80 valid dated rows.

## GitHub
Create a public repository named `Gold-Price-Analysis-and-Prediction-DMT`. Upload the extracted project contents. Do not upload private credentials or confidential datasets.

## Important methodology note
The dashboard uses a chronological holdout split and compares Random Forest, Gradient Boosting and a naive last-value baseline. Forecasts are recursively generated from lag and rolling features. The app's forecast column is named "XGBoost forecast" for continuity with the proposed project title only if you later replace the model with XGBoost; in this starter version, it is produced by the best of the two scikit-learn models. Rename the column or install/use XGBoost if required by your guide. This is an academic demonstration, not financial advice.
