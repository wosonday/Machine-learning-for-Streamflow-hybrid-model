import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from load_data import (X_test, X_train, y_train_err, y_test_err,
                       Sim_test, Qobs_test, test, train, feature_cols)
from metrix import evaluate_hybrid, evaluate_hybrid_stratified, compare_models
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV

import joblib


pipe_lr = Pipeline([
    ('scaler', StandardScaler()),
    ('model',  LinearRegression())
])

pipe_lr.fit(X_train, y_train_err)
joblib.dump(pipe_lr, 'models/lr_hybrid_songba.pkl')
pred_err_lr = pipe_lr.predict(X_test)
pred_lr = Sim_test + pred_err_lr

# Evaluation overall
evaluate_hybrid("Linear Regression", Qobs_test, Sim_test, pred_err_lr)

# Đánh giá stratified
strat_lr = evaluate_hybrid_stratified("Linear Regression", test, pred_err_lr)
pipe_rf = Pipeline([
    ('scaler', StandardScaler()),
    ('model',  RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    ))
])


pipe_rf.fit(X_train, y_train_err)
joblib.dump(pipe_rf, 'models/rf_hybrid_songba.pkl')
pred_err_rf = pipe_rf.predict(X_test)
pred_rf = Sim_test + pred_err_rf


evaluate_hybrid("Random Forest", Qobs_test, Sim_test, pred_err_rf)
strat_rf = evaluate_hybrid_stratified("Random Forest", test, pred_err_rf)

pipe_xgb = Pipeline([
    ('scaler', StandardScaler()),
    ('model', XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        random_state=42,
        n_jobs=-1,
        verbosity=0
        ))
])

pipe_xgb.fit(X_train, y_train_err)
pred_err_xgb = pipe_xgb.predict(X_test)
pred_xgb = Sim_test + pred_err_xgb


evaluate_hybrid("XGBoost", Qobs_test, Sim_test, pred_err_xgb)
strat_xgb = evaluate_hybrid_stratified("XGBoost", test, pred_err_xgb)

joblib.dump(pipe_xgb, 'models/xgb_hybrid_songba.pkl')

# Call 3 strat results
df_compare = compare_models({
    'Linear Regression': strat_lr,
    'Random Forest':     strat_rf,
    'XGBoost':           strat_xgb,
})


# TimeSeriesSplit: 5 folds
tscv = TimeSeriesSplit(n_splits=5, gap=30)
param_grid = {
    'model__n_estimators':    [300, 400 ,500, 700],
    'model__max_depth':       [3, 4, 5, 6, 7],
    'model__learning_rate':   [0.01, 0.03 ,0.05],
    'model__min_child_weight':[3, 5, 10],
    'model__subsample':       [0.7, 0.8, 0.9],
}

search = GridSearchCV(
    pipe_xgb,
    param_grid,
    cv=tscv,
    scoring='neg_mean_squared_error',
    n_jobs=-1,
    verbose=1
)
search.fit(X_train, y_train_err)

joblib.dump(search, 'models/xgb_search_hybrid_songba.pkl')

print(f"Best params: {search.best_params_}")
print(f"Best CV RMSE: {np.sqrt(-search.best_score_):.2f} m³/s")

# Evaluation best model
pred_err_xgb_tuned = search.best_estimator_.predict(X_test)
evaluate_hybrid("XGBoost Tuned", Qobs_test, Sim_test, pred_err_xgb_tuned)
strat_xgb_tuned = evaluate_hybrid_stratified("XGBoost Tune d", test, pred_err_xgb_tuned)

df_compare_ = compare_models({
    'Linear Regression': strat_lr,
    'Random Forest':     strat_rf,
    'XGBoost':           strat_xgb,
    'XGBoost Tuned':     strat_xgb_tuned,
})