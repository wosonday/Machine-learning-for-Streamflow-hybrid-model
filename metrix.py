import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def nse(obs, sim):
    """Nash-Sutcliffe Efficiency"""
    return 1 - np.sum((obs - sim)**2) / np.sum((obs - obs.mean())**2)

def kge(obs, sim):
    """Kling-Gupta Efficiency (Gupta et al., 2009)."""
    r = np.corrcoef(obs, sim)[0, 1]
    alpha = sim.std() / obs.std()
    beta  = sim.mean() / obs.mean()
    return 1 - np.sqrt((r-1)**2 + (alpha-1)**2 + (beta-1)**2)

def rmse_(obs, sim):
    return np.sqrt(np.mean((obs - sim) ** 2))

# ── evaluate function hybrid  ──────────────────────
def evaluate_hybrid(name, Qobs, Qsim, error_pred):
    Qobs       = np.array(Qobs)
    Qsim       = np.array(Qsim)
    error_pred = np.array(error_pred)
    Q_hybrid   = Qsim + error_pred

    nse_swat   = nse(Qobs, Qsim)
    nse_hybrid = nse(Qobs, Q_hybrid)
    kge_hybrid = kge(Qobs, Q_hybrid)
    rmse       = rmse_(Qobs, Q_hybrid)
    delta_nse  = nse_hybrid - nse_swat

    print(f"\n{'='*45}")
    print(f"  {name}")
    print(f"{'='*45}")
    print(f"  NSE  SWAT     : {nse_swat:.4f}")
    print(f"  NSE  Hybrid   : {nse_hybrid:.4f}  ({delta_nse:+.4f})")
    print(f"  KGE  Hybrid   : {kge_hybrid:.4f}")
    print(f"  RMSE Hybrid   : {rmse:.2f} m³/s")

    return {
        "name": name, "Q_hybrid": Q_hybrid,
        "NSE_swat": nse_swat, "NSE_hybrid": nse_hybrid,
        "KGE": kge_hybrid, "RMSE": rmse, "dNSE": delta_nse
    }


def evaluate_hybrid_stratified(name, test_df, error_pred, flow_col='Qobs'):
    """
    Fully evaluation: Overall + seasonal + flow regime.

    Parameters
    ----------
    test_df    : test DataFrame have Qobs_original, Sim_original
    error_pred : array error ML predicted
    """
    Qobs = test_df['Qobs_original'].values
    Qsim = test_df['Sim_original'].values
    Q_hybrid = Qsim + np.array(error_pred)

    results = {}

    # ── 1. Overall evaluation ────────────────────────────────────────────────
    results['overall'] = {
        'NSE_swat': nse(Qobs, Qsim),
        'NSE_hybrid': nse(Qobs, Q_hybrid),
        'KGE_swat': kge(Qobs, Qsim),
        'KGE_hybrid': kge(Qobs, Q_hybrid),
        'RMSE_swat': rmse_(Qobs, Qsim),
        'RMSE_hybrid': rmse_(Qobs, Q_hybrid)
        }

    # ── 2. seasonal  ───────────────────────────────────────────────
    seasons = {
        'Flood seasion (8–12)': test_df.index.month.isin([8, 9, 10, 11, 12]),
        'dry seasion (1–4)': test_df.index.month.isin([1, 2, 3, 4]),
        'Trans seasion (5–7)': test_df.index.month.isin([5, 6, 7]),
        }
    results['seasonal'] = {}
    for season_name, mask in seasons.items():
        if mask.sum() < 30:
            continue
        results['seasonal'][season_name] = {
            'NSE_swat': nse(Qobs[mask], Qsim[mask]),
            'NSE_hybrid': nse(Qobs[mask], Q_hybrid[mask]),
            'KGE_hybrid': kge(Qobs[mask], Q_hybrid[mask]),
            'n_days': mask.sum()
            }

    # ── 3 flow regime ───────────────────────────────────────
    q25, q75, q95 = np.percentile(Qobs, [25, 75, 95])
    regimes = {
        f'Low flow (Q < {q25:.0f})': Qobs < q25,
        f'Medium flow ({q25:.0f}–{q75:.0f})': (Qobs >= q25) & (Qobs < q75),
        f'High flow ({q75:.0f}–{q95:.0f})': (Qobs >= q75) & (Qobs < q95),
        f'Extreme (Q > {q95:.0f})': Qobs >= q95,
        }
    results['flow_regime'] = {}
    for regime_name, mask in regimes.items():
        if mask.sum() < 20:
            continue
        results['flow_regime'][regime_name] = {
            'NSE_swat': nse(Qobs[mask], Qsim[mask]),
            'NSE_hybrid': nse(Qobs[mask], Q_hybrid[mask]),
            'RMSE_hybrid': np.sqrt(np.mean((Qobs[mask] - Q_hybrid[mask]) ** 2)),
            'n_days': mask.sum()
            }

    # ── 4. Đánh giá từng năm ────────────────────────────────────────────────
    results['yearly'] = {}
    for year in sorted(test_df.index.year.unique()):
        mask = test_df.index.year == year
        if mask.sum() < 30:
            continue
        results['yearly'][year] = {
            'NSE_swat': nse(Qobs[mask], Qsim[mask]),
            'NSE_hybrid': nse(Qobs[mask], Q_hybrid[mask]),
            }

    # ── Result ──────────────────────────────────────────────────────────
    print(f"\n{'=' * 52}")
    print(f"  {name} — Stratified Evaluation")
    print(f"{'=' * 52}")

    print(f"\n{'  [Overall]'}")
    r = results['overall']
    print(f"  NSE : {r['NSE_swat']:.4f} → {r['NSE_hybrid']:.4f}  ({r['NSE_hybrid'] - r['NSE_swat']:+.4f})")
    print(f"  KGE : {r['KGE_swat']:.4f} → {r['KGE_hybrid']:.4f}  ({r['KGE_hybrid'] - r['KGE_swat']:+.4f})")
    print(f"  RMSE: {r['RMSE_swat']:.1f} → {r['RMSE_hybrid']:.1f} m³/s")

    print(f"\n  [SEASONAL]")
    print(f"  {'Mùa':<24} {'NSE_SWAT':>10} {'NSE_hybrid':>12} {'KGE_hybrid':>12}")
    print(f"  {'-' * 58}")
    for s, r in results['seasonal'].items():
        print(f"  {s:<24} {r['NSE_swat']:>10.4f} {r['NSE_hybrid']:>12.4f} {r['KGE_hybrid']:>12.4f}")

    print(f"\n  [FLOW REGIME]")
    print(f"  {'Regime':<32} {'NSE_SWAT':>10} {'NSE_hybrid':>12}")
    print(f"  {'-' * 54}")
    for reg, r in results['flow_regime'].items():
        print(f"  {reg:<32} {r['NSE_swat']:>10.4f} {r['NSE_hybrid']:>12.4f}")

    print(f"\n  [BY YEAR] NSE_SWAT → NSE_hybrid")
    for yr, r in results['yearly'].items():
        delta = r['NSE_hybrid'] - r['NSE_swat']
        bar = '█' * int(abs(delta) * 30)
        sign = '+' if delta >= 0 else '-'
        print(f"  {yr}: {r['NSE_swat']:.3f} → {r['NSE_hybrid']:.3f}  {sign}{bar}")

    return results


def compare_models(results_dict):
    """
    results_dict = {
        'Linear Regression': strat_lr,
        'Random Forest':     strat_rf,
        'XGBoost':           strat_xgb,
    }
    """
    rows = []
    for name, r in results_dict.items():
        ov = r['overall']
        sea = r['seasonal']

        # Lấy key theo tên thực tế trong dict
        flood_key = [k for k in sea if '8–12' in k][0]
        dry_key = [k for k in sea if 'kiệt' in k][0]
        trans_key = [k for k in sea if 'tiếp' in k][0]

        rows.append({
            'Model':          name,
            'NSE_overall':    ov['NSE_hybrid'],
            'KGE_overall':    ov['KGE_hybrid'],
            'RMSE':           ov['RMSE_hybrid'],
            'NSE_flood':      sea[flood_key]['NSE_hybrid'],
            'NSE_dry':        sea[dry_key]['NSE_hybrid'],
            'NSE_trans_key':  sea[trans_key]['NSE_hybrid'],
        })

    df_cmp = pd.DataFrame(rows).set_index('Model')
    pd.set_option('display.float_format', '{:.4f}'.format)
    print("\n" + "="*75)
    print("  COMPARE HYBRID MODELS— SWAT + ML  (Sông Ba)")
    print("="*75)
    print(df_cmp.to_string())
    print("="*75)
    print(f"\n Original SWAT Baseline: NSE = 0.4591, KGE = 0.4345, RMSE = 400.68 m³/s")
    return df_cmp




def analyze_error_conditions(test_df, error_pred, feature_cols, top_n=5):
    """
    Analyze delta error BY physical base.
    """
    df = test_df.copy()
    df['error_pred'] = error_pred
    df['error_true'] = df['target_error']
    df['Q_hybrid']   = df['Sim_original'] + error_pred

    # ── STEP 1: Error SW bins ─────────────────────────────────────
    df['SW_bin'] = pd.qcut(df['SW_t'], q=5,
                           labels=['Rất khô', 'Khô', 'Trung bình', 'Ẩm', 'Rất ẩm'])

    sw_analysis = df.groupby('SW_bin').agg(
        error_mean=('error_true', 'mean'),
        error_std=('error_true', 'std'),
        n_days=('error_true', 'count'),
        Q_sim_mean=('Sim_original', 'mean'),
        Q_hybrid_mean=('Q_hybrid', 'mean'),
        ).round(2)
    print("\n[PHÂN TÍCH THEO TRẠNG THÁI ĐỘ ẨM ĐẤT (SW)]")
    print(sw_analysis.to_string())

    # ── STEP 2: Error by month × SW ──────────────────────────────────
    df['month'] = df.index.month
    pivot = df.groupby(['month', 'SW_bin'])['error_true'].mean().unstack()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    pivot.plot(kind='bar', ax=axes[0], colormap='RdYlGn')
    axes[0].axhline(0, color='black', lw=1)
    axes[0].set_title('Error MEAN BY MONTH × SW\n(negative sign = SWAT underprediction)')
    axes[0].set_xlabel('MONTH')
    axes[0].set_ylabel('Error mean (m³/s)')
    axes[0].legend(title='SW bin', fontsize=8)

    # ── Step 3: Frequency of extreme event ────────────────────────────
    cond_extreme = (
            df.index.month.isin([8, 9, 10, 11, 12]) &
            (df['SW_bin'] == 'Very wet')
    )
    freq_hist = cond_extreme.mean() * 100

    print(f"\n[FREQUENCY HISTORY ]")
    print(f"  Flood season + SW very wet: {freq_hist:.1f}% number of days")
    print(f"  Error mean in Flood season + SW very wet: {df[cond_extreme]['error_true'].mean():.1f} m³/s")
    print(f"  Error std Flood season + SW very wet: {df[cond_extreme]['error_true'].std():.1f} m³/s")

    # ── STEP 4: Scatter error vs per important feature ───────────────
    top_features = ['SW', 'Sim_t', 'rain_roll7_sum', 'cos_doy', 'rain_mean']
    for i, feat in enumerate(top_features[:4]):
        if feat not in df.columns:
            continue
        axes[1].scatter(df[feat], df['error_true'],
                        alpha=0.1, s=4, label=feat)

    axes[1].axhline(0, color='red', lw=1)
    axes[1].set_xlabel('Feature value')
    axes[1].set_ylabel('Actual Error (m³/s)')
    axes[1].set_title('Error vs Features (scatter)')

    plt.tight_layout()
    plt.show()

    return df, sw_analysis



def compare_conditions_hist_future(test_df, future_df,
                                    err_hist, err_future,
                                    sw_col='SW_t',
                                    scenario_name='SSP5-8.5'):
    """
    Compare condition error in history and future

    Parameters
    ----------
    test_df     : DataFrame test hist — have SW, Sim_original, target_error
    future_df   : DataFrame future — have SW, Sim (dont have Qobs)
    err_hist    : array error ML predicted in HISTORICAL test
    err_future  : array error ML predicted in FUTURE test
    """
    results = {}

    for label, df_, err_ in [
        ('HISTORICAL (TEST)',  test_df,   err_hist),
        (scenario_name,     future_df, err_future),
    ]:
        err_ = np.array(err_)
        n_total = len(err_)

        # SW
        if sw_col in df_.columns:
            sw_vals = df_[sw_col].values[:n_total]
        else:
            print(f"  [{label}] Dont match any columns '{sw_col}' — skip SW analysis")
            sw_vals = np.zeros(n_total)

        # SW layer
        sw_q80 = np.percentile(sw_vals, 80)   # "very wet" threshold
        sw_q20 = np.percentile(sw_vals, 20)   # "very dry" threshold

        # High underprediction condition  — error < -200 m³/s
        cond_under  = err_ < -200
        #   Flood season + SW very wet condition — most dangerous
        month_arr   = df_.index.month.values[:n_total]
        cond_danger_wet = (np.isin(month_arr, [8,9,10,11,12])) & (sw_vals >= sw_q80)
        cond_danger_dry = (np.isin(month_arr, [8,9,10,11,12])) & (sw_vals <= sw_q20)

        results[label] = {
            'n_total':         n_total,
            'err_mean':        err_.mean(),
            'err_std':         err_.std(),
            'freq_under':      cond_under.mean() * 100,
            'mean_under':      err_[cond_under].mean() if cond_under.any() else 0,
            'freq_danger_wet':     cond_danger_wet.mean() * 100,
            'mean_danger_wet':     err_[cond_danger_wet].mean() if cond_danger_wet.any() else 0,
            'freq_danger_dry':     cond_danger_dry.mean() * 100,
            'mean_danger_dry':     err_[cond_danger_dry].mean() if cond_danger_dry.any() else 0,
            'delta_acc_yr':    err_.sum() / n_total * 365,
        }

        print(f"\n{'='*50}")
        print(f"  [{label}]")
        print(f"{'='*50}")
        print(f"  Sum of day analize     : {n_total:,}")
        print(f"  Error mean all         : {err_.mean():+.1f} m³/s")
        print(f"  Error Std              : {err_.std():.1f} m³/s")
        print(f"  Number of days severely underpred    : {cond_under.sum():,} ({cond_under.mean()*100:.1f}%)")
        print(f"  Error mean underpred     : {results[label]['mean_under']:+.1f} m³/s")
        print(f"  Flood season + SW very wet   : {cond_danger_wet.sum():,} ({cond_danger_wet.mean()*100:.1f}%)")
        print(f"  Flood season + SW very dry   : {cond_danger_dry.sum():,} ({cond_danger_dry.mean()*100:.1f}%)")
        print(f"  Error mean wet condition  : {results[label]['mean_danger_wet']:+.1f} m³/s")
        print(f"  Error mean dry condition  : {results[label]['mean_danger_dry']:+.1f} m³/s")
        print(f"  Delta cumulative/year     : {results[label]['delta_acc_yr']:+.0f} m³/s·day")

    # ── So sánh trực quan ────────────────────────────────────────────────────
    labels_plot = list(results.keys())
    fig, axes   = plt.subplots(1, 3, figsize=(14, 5))

    # 1. Phân phối error
    ax = axes[0]
    for label, df_, err_ in [('Lịch sử', test_df, err_hist),
                               (scenario_name, future_df, err_future)]:
        ax.hist(np.array(err_), bins=80, alpha=0.5, label=label, density=True)
    ax.axvline(0, color='red', lw=1)
    ax.set_xlabel('Error predicted (m³/s)')
    ax.set_title('Error distribution: history vs. future')
    ax.legend()

    # 2. Error mean by year
    ax = axes[1]
    months = range(1, 13)
    for label, df_, err_ in [('Historical', test_df, err_hist),
                               (scenario_name, future_df, err_future)]:
        err_  = np.array(err_)
        month_ = df_.index.month.values[:len(err_)]
        monthly_mean = [err_[month_ == m].mean() if (month_ == m).any()
                        else 0 for m in months]
        ax.plot(months, monthly_mean, marker='o', label=label)
    ax.axhline(0, color='black', lw=0.8)
    ax.set_xticks(list(months))
    ax.set_xticklabels(['1','2','3','4','5','6',
                         '7','8','9','10','11','12'])
    ax.set_ylabel('Error mean (m³/s)')
    ax.set_title('Error by month')
    ax.legend()

    # 3. Frequency of dangerous condition
    ax = axes[2]
    freq_vals = [results[l]['freq_danger_wet'] for l in labels_plot]
    colors    = ['steelblue', 'tomato']
    ax.bar(labels_plot, freq_vals, color=colors, alpha=0.8, edgecolor='none')
    ax.set_ylabel('% days')
    ax.set_title('Frequencyt: Flood season + SW very wet')
    for i, v in enumerate(freq_vals):
        ax.text(i, v + 0.2, f'{v:.1f}%', ha='center', fontsize=10)

    plt.tight_layout()
    plt.show()

    return results
