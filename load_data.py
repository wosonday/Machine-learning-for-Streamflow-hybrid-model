import pandas as pd
import json

"""
        #After 2010, 
        hydroelectric dams were operating at full capacity; 
        this assessment is only used for learning purposes. 
"""

df = pd.read_csv('data/hist.csv', index_col=0, parse_dates=True)
df = df.loc[:'2009-12-31']

rain_cols = ['P1','P2','P3','P4','P5','P6','P7','P8','P9']

import pandas as pd



######### NOTICE: ADD OBS data if wanna use in data/hist.csv file

def build_features_hybrid(df, rain_cols=None):
    """
    Feature matrix cho SWAT + ML hybrid.

    Rule: Do not have any Qobs info in training data.
    Input : just Qsim (SWAT) and rainfall.
    Target: error = Qobs - Qsim  (just use in train, don't use in predict)
    """
    feat = pd.DataFrame(index=df.index)

    # --- Features SWAT Simulation ---
    for lag in [1, 2, 3, 7, 14, 30]:
        feat[f'Sim_lag{lag}'] = df['Sim'].shift(lag)

    feat['Sim_roll7_mean'] = df['Sim'].shift(1).rolling(7).mean()
    feat['Sim_roll30_mean'] = df['Sim'].shift(1).rolling(30).mean()
    feat['Sim_roll7_std'] = df['Sim'].shift(1).rolling(7).std()

    # add Simulation_t and Soil_Water_t
    feat['Sim_t'] = df['Sim']
    feat['SW_t'] = df['SW']

    # --- Features rainfall ---
    if rain_cols:
        df_rain = df[rain_cols]
        feat['rain_mean'] = df_rain.mean(axis=1)
        feat['rain_max'] = df_rain.max(axis=1)
        feat['rain_wet_fraction'] = (df_rain > 0).mean(axis=1)
        feat['rain_std'] = df_rain.std(axis=1)

        # Lag of rainfall
        for lag in [1, 2, 3, 5, 7]:
            feat[f'rain_mean_lag{lag}'] = feat['rain_mean'].shift(lag)

        feat['rain_roll3_sum'] = feat['rain_mean'].shift(1).rolling(3).sum()
        feat['rain_roll7_sum'] = feat['rain_mean'].shift(1).rolling(7).sum()


    # --- Features sesional ---
    # feat['sin_doy'] = np.sin(2 * np.pi * df.index.dayofyear / 365.25)
    feat['cos_doy'] = np.cos(2 * np.pi * df.index.dayofyear / 365.25)
    feat['month'] = df.index.month

    # --- Target: error  ---
    feat['target_error'] = df['Qobs'] - df['Sim']

    # keep Sim and obs to caculate Q_hybrid
    feat['Sim_original'] = df['Sim']
    feat['Qobs_original'] = df['Qobs']  # for evaluation purpose only

    return feat.dropna()

# Chạy với dữ liệu của bạn
features_df = build_features_hybrid(df, rain_cols=rain_cols)


# Tách features / targets
meta_cols = ['target_error', 'Sim_original', 'Qobs_original']
feature_cols = [c for c in features_df.columns if c not in meta_cols]

print(f"Feature matrix: {features_df.shape}")
print(f"Số features đưa vào ML: {len(feature_cols)}")
print(f"\nDanh sách features:")
for c in feature_cols:
    print(f"  {c}")


# ── Train/test split ───────────────────────────
split_year = 2000

train = features_df[features_df.index.year < split_year]
test  = features_df[features_df.index.year >= split_year]

X_train = train[feature_cols]
X_test  = test[feature_cols]

# Target là error — không phải Qobs
y_train_err = train['target_error']
y_test_err  = test['target_error']

# Giữ lại để đánh giá Q_hybrid
Sim_test  = test['Sim_original']
Qobs_test = test['Qobs_original']


print(f"Train: {train.index.min().date()} → {train.index.max().date()} ({len(train):,} ngày)")
print(f"Test : {test.index.min().date()} → {test.index.max().date()} ({len(test):,} ngày)")
print(f"\nStatistic target (error):")
print(f"  Mean : {y_train_err.mean():.2f} m³/s  ← bias hệ thống của SWAT")
print(f"  Std  : {y_train_err.std():.2f} m³/s")
print(f"  Min  : {y_train_err.min():.2f} m³/s")
print(f"  Max  : {y_train_err.max():.2f} m³/s")


#save columns features
with open('models/feature_cols.json', 'w') as f:
    json.dump(feature_cols, f)