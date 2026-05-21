import joblib
import json
import pandas as pd

from load_data import X_test, Sim_test, test
from metrix import analyze_error_conditions, compare_conditions_hist_future


df_future = pd.read_csv('data/future.csv', index_col=0, parse_dates=True)
rain_cols = ['P1','P2','P3','P4','P5','P6','P7','P8','P9']

future_feat = pd.read_csv('data/future_feat.csv', index_col=0, parse_dates=True)

# pipe_lr = joblib.load('models/lr_hybrid_songba.pkl')
with open('models/feature_cols.json') as f:
    expected_cols = json.load(f)

pipe_xgb_tuned = joblib.load('models/xgb_search_hybrid_songba.pkl')

hist_err_xgb   = pipe_xgb_tuned.predict(X_test)          # error historical
future_err_xgb = pipe_xgb_tuned.predict(                  # error future
    future_feat[expected_cols]
)

# Q_hybrid
hist_xgb   = Sim_test.values + hist_err_xgb
future_xgb = df_future['Sim'].values[-len(future_err_xgb):] + future_err_xgb

df_analyzed, sw_table = analyze_error_conditions(
    test,
    hist_err_xgb,
    expected_cols
)

compare_results = compare_conditions_hist_future(
    test_df       = test,
    future_df     = future_feat,
    err_hist      = hist_err_xgb,
    err_future    = future_err_xgb,
    sw_col        = 'SW_t',
    scenario_name = 'SSP5-8.5'
)