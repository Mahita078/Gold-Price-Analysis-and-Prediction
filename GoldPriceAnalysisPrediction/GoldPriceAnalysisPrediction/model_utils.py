from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor

BASE=Path(__file__).resolve().parent
DATA_PATH=BASE/"data"/"gold_prices_sample.csv"

def load_data(source=None):
    df=pd.read_csv(DATA_PATH if source is None else source)
    cols={c.lower().strip():c for c in df.columns}
    date_col=next((cols[k] for k in ["date","datetime","timestamp"] if k in cols),None)
    close_col=next((cols[k] for k in ["close","price","gold_price","adj close","adj_close"] if k in cols),None)
    if date_col is None or close_col is None:
        raise ValueError("CSV must contain a Date column and a Close (or Price) column.")
    df=df.rename(columns={date_col:"Date",close_col:"Close"})
    df["Date"]=pd.to_datetime(df["Date"],errors="coerce")
    for c in ["Open","High","Low","Volume"]:
        if c not in df.columns: df[c]=np.nan
        df[c]=pd.to_numeric(df[c],errors="coerce")
    df["Close"]=pd.to_numeric(df["Close"],errors="coerce")
    df=df.dropna(subset=["Date","Close"]).sort_values("Date").drop_duplicates("Date")
    df=df.set_index("Date")
    for c in ["Open","High","Low"]:
        df[c]=df[c].fillna(df["Close"])
    df["Volume"]=df["Volume"].fillna(0)
    if len(df)<80: raise ValueError("Please provide at least 80 daily observations for a meaningful demonstration.")
    return df[["Open","High","Low","Close","Volume"]]

def prepare_features(df):
    x=df.copy()
    x["Return1"]=x.Close.pct_change()
    x["MA7"]=x.Close.rolling(7).mean()
    x["MA30"]=x.Close.rolling(30).mean()
    x["Volatility7"]=x.Return1.rolling(7).std()
    x["Lag1"]=x.Close.shift(1);x["Lag2"]=x.Close.shift(2);x["Lag7"]=x.Close.shift(7);x["Lag14"]=x.Close.shift(14)
    x["DayOfWeek"]=x.index.dayofweek;x["Month"]=x.index.month
    return x.dropna()

def _feature_frame(series):
    d=pd.DataFrame({"Close":series})
    return prepare_features(d.assign(Open=series,High=series,Low=series,Volume=0))

def train_models(df,horizon=30):
    feat=prepare_features(df)
    cols=["Return1","MA7","MA30","Volatility7","Lag1","Lag2","Lag7","Lag14","DayOfWeek","Month"]
    X=feat[cols];y=feat["Close"]
    split=max(int(len(X)*.8),len(X)-120)
    split=min(split,len(X)-10)
    Xtr,Xte=X.iloc[:split],X.iloc[split:];ytr,yte=y.iloc[:split],y.iloc[split:]
    models={
      "Random Forest":RandomForestRegressor(n_estimators=180,max_depth=8,min_samples_leaf=2,random_state=42,n_jobs=-1),
      "Gradient Boosting":HistGradientBoostingRegressor(max_iter=150,learning_rate=.06,l2_regularization=1.0,random_state=42)
    }
    metric_rows=[]
    fitted={}
    for name,m in models.items():
        m.fit(Xtr,ytr);pred=m.predict(Xte);fitted[name]=m
        metric_rows.append({"Model":name,"MAE":mean_absolute_error(yte,pred),"RMSE":mean_squared_error(yte,pred)**.5})
    naive=yte.shift(1).fillna(ytr.iloc[-1])
    metric_rows.append({"Model":"Naive baseline","MAE":mean_absolute_error(yte,naive),"RMSE":mean_squared_error(yte,naive)**.5})
    best=fitted[min(metric_rows[:2],key=lambda r:r["RMSE"])["Model"]]
    # Refit selected estimator on all available features before recursive prediction.
    best.fit(X,y)
    history=df.Close.copy()
    dates=[];preds=[];baseline=[]
    for _ in range(int(horizon)):
        f=_feature_frame(history)
        row=f.iloc[-1:][cols]
        next_date=history.index[-1]+pd.Timedelta(days=1)
        p=float(best.predict(row)[0])
        # Preserve non-negative prices; weekends are not removed because source may contain daily data.
        p=max(0,p)
        dates.append(next_date);preds.append(p);baseline.append(float(history.iloc[-1]))
        history.loc[next_date]=p
    forecast=pd.DataFrame({"XGBoost forecast":preds,"Naive baseline":baseline},index=pd.DatetimeIndex(dates,name="Date"))
    # Note: sklearn HistGradientBoosting/RandomForest used; label is intentionally generic in UI.
    return fitted,forecast,pd.DataFrame(metric_rows).round(3)
