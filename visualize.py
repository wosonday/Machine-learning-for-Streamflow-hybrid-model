import matplotlib.pyplot as plt
import numpy as np


def  plot_ml_results(
    y_test,
    y_pred,
    sim_series=None,
    model_name="Model",
    nse=None,
    start_year=None,
    end_year=None,
    figsize=(14, 10)
):
    """
    Visualize ML hydrology / SWAT hybrid results.

    Parameters
    ----------
    y_test : pd.Series
    y_pred : array-like
    sim_series : pd.Series, optional
    model_name : str
    nse : float, optional
    start_year : int, optional
    end_year : int, optional
    figsize : tuple
    """

    y_pred = np.asarray(y_pred)
    idx_plot = y_test.index
    if start_year is not None:
        idx_plot = idx_plot[idx_plot.year >= start_year]
    if end_year is not None:
        idx_plot = idx_plot[idx_plot.year <= end_year]

    y_plot = y_test.loc[idx_plot]
    pred_plot = y_pred[:len(idx_plot)]

    # Residual
    residual = y_plot.values - pred_plot

    # Figure
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    # 1. Time series
    ax = axes[0, 0]

    ax.plot(
        idx_plot,
        y_plot,
        label="Qobs",
        color="steelblue",
        lw=1.2
    )

    ax.plot(
        idx_plot,
        pred_plot,
        label=model_name,
        color="tomato",
        lw=1,
        alpha=0.8
    )

    if sim_series is not None:
        ax.plot(
            idx_plot,
            sim_series.loc[idx_plot],
            label="SWAT Sim",
            color="gray",
            lw=0.8,
            linestyle="--",
            alpha=0.7
        )

    ax.set_title("Time Series")
    ax.set_ylabel("Discharge (m³/s)")
    ax.legend(fontsize=9)

    # 2. Scatter plot
    ax = axes[0, 1]

    ax.scatter(
        y_plot,
        pred_plot,
        alpha=0.15,
        s=6,
        color="steelblue"
    )

    lim_max = max(y_plot.max(), pred_plot.max()) * 1.05

    ax.plot(
        [0, lim_max],
        [0, lim_max],
        "r--",
        lw=1,
        label="1:1"
    )

    ax.set_xlabel("Observed Q (m³/s)")
    ax.set_ylabel("Predicted Q (m³/s)")
    ax.set_title("Observed vs Predicted")
    ax.legend()

    # 3. Residual plot
    ax = axes[1, 0]

    ax.scatter(
        pred_plot,
        residual,
        alpha=0.15,
        s=6,
        color="purple"
    )

    ax.axhline(0, color="red", lw=1)

    ax.set_xlabel("Predicted Q (m³/s)")
    ax.set_ylabel("Residual (m³/s)")
    ax.set_title("Residual Plot")

    # 4. Residual distribution
    ax = axes[1, 1]

    ax.hist(
        residual,
        bins=80,
        color="steelblue",
        edgecolor="none",
        alpha=0.7
    )

    ax.axvline(0, color="red", lw=1)

    ax.set_title("Residual Distribution")
    ax.set_xlabel("Residual")
    ax.set_ylabel("Frequency")

    # Suptitle
    if nse is not None:
        title = f"{model_name} — NSE: {nse:.4f}"
    else:
        title = model_name
    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    return fig, axes