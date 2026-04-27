"""Visualization functions for statistical analyses."""

import os
import uuid

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

RESULT_FOLDER = "static/results"


def save_plot(fig):
    """Save a matplotlib figure and return the URL path."""
    os.makedirs(RESULT_FOLDER, exist_ok=True)
    fname = f"plot_{uuid.uuid4().hex}.png"
    fpath = os.path.join(RESULT_FOLDER, fname)
    fig.savefig(fpath, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return "/" + fpath


def plot_histogram(df, variables, **kwargs):
    """Create histogram(s)."""
    if not variables:
        return None
    cols = [v for v in variables if v in df.columns and np.issubdtype(df[v].dtype, np.number)]
    if not cols:
        return None

    n = len(cols)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), squeeze=False)
    for i, col in enumerate(cols):
        ax = axes[0][i]
        data = df[col].dropna()
        ax.hist(data, bins="auto", edgecolor="black", alpha=0.7, color="#4e79a7")
        ax.set_title(f"Histogram of {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Frequency")
        mean_val = data.mean()
        ax.axvline(mean_val, color="red", linestyle="--", label=f"Mean={mean_val:.2f}")
        ax.legend()

    fig.tight_layout()
    return save_plot(fig)


def plot_boxplot(df, variables, **kwargs):
    """Create boxplot(s)."""
    if not variables:
        return None

    if len(variables) >= 2:
        num_var = None
        cat_var = None
        for v in variables:
            if v in df.columns:
                if np.issubdtype(df[v].dtype, np.number) and num_var is None:
                    num_var = v
                elif not np.issubdtype(df[v].dtype, np.number) and cat_var is None:
                    cat_var = v
        if num_var and cat_var:
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.boxplot(data=df, x=cat_var, y=num_var, ax=ax, palette="Set2")
            ax.set_title(f"Boxplot of {num_var} by {cat_var}")
            return save_plot(fig)

    cols = [v for v in variables if v in df.columns and np.issubdtype(df[v].dtype, np.number)]
    if not cols:
        return None

    fig, ax = plt.subplots(figsize=(max(6, len(cols) * 1.5), 5))
    df[cols].boxplot(ax=ax)
    ax.set_title("Boxplot")
    return save_plot(fig)


def plot_scatter(df, variables, **kwargs):
    """Create scatter plot."""
    cols = [v for v in variables if v in df.columns and np.issubdtype(df[v].dtype, np.number)]
    if len(cols) < 2:
        return None

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.regplot(data=df, x=cols[0], y=cols[1], ax=ax, scatter_kws={"alpha": 0.6})
    ax.set_title(f"Scatter Plot: {cols[0]} vs {cols[1]}")
    return save_plot(fig)


def plot_bar_chart(df, variables, **kwargs):
    """Create bar chart."""
    if not variables:
        return None

    col = variables[0]
    if col not in df.columns:
        return None

    fig, ax = plt.subplots(figsize=(8, 5))
    vc = df[col].value_counts().head(20)
    vc.plot(kind="bar", ax=ax, color="#4e79a7", edgecolor="black")
    ax.set_title(f"Bar Chart of {col}")
    ax.set_xlabel(col)
    ax.set_ylabel("Count")
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    return save_plot(fig)


def plot_pie_chart(df, variables, **kwargs):
    """Create pie chart."""
    if not variables:
        return None

    col = variables[0]
    if col not in df.columns:
        return None

    fig, ax = plt.subplots(figsize=(7, 7))
    vc = df[col].value_counts().head(10)
    ax.pie(vc.values, labels=vc.index, autopct="%1.1f%%", startangle=90)
    ax.set_title(f"Pie Chart of {col}")
    return save_plot(fig)


def plot_heatmap(df, variables, **kwargs):
    """Create correlation heatmap."""
    if variables:
        cols = [v for v in variables if v in df.columns and np.issubdtype(df[v].dtype, np.number)]
    else:
        cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if len(cols) < 2:
        return None

    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(max(8, len(cols)), max(6, len(cols) * 0.8)))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax,
                square=True, linewidths=0.5)
    ax.set_title("Correlation Heatmap")
    fig.tight_layout()
    return save_plot(fig)


def plot_violin(df, variables, **kwargs):
    """Create violin plot."""
    if not variables:
        return None

    if len(variables) >= 2:
        num_var = None
        cat_var = None
        for v in variables:
            if v in df.columns:
                if np.issubdtype(df[v].dtype, np.number) and num_var is None:
                    num_var = v
                elif not np.issubdtype(df[v].dtype, np.number) and cat_var is None:
                    cat_var = v
        if num_var and cat_var:
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.violinplot(data=df, x=cat_var, y=num_var, ax=ax, palette="Set2")
            ax.set_title(f"Violin Plot of {num_var} by {cat_var}")
            return save_plot(fig)

    cols = [v for v in variables if v in df.columns and np.issubdtype(df[v].dtype, np.number)]
    if not cols:
        return None

    fig, ax = plt.subplots(figsize=(max(6, len(cols) * 1.5), 5))
    sns.violinplot(data=df[cols], ax=ax, palette="Set2")
    ax.set_title("Violin Plot")
    return save_plot(fig)


def plot_density(df, variables, **kwargs):
    """Create density / KDE plot."""
    cols = [v for v in variables if v in df.columns and np.issubdtype(df[v].dtype, np.number)]
    if not cols:
        return None

    fig, ax = plt.subplots(figsize=(8, 5))
    for col in cols:
        sns.kdeplot(data=df[col].dropna(), ax=ax, label=col, fill=True, alpha=0.3)
    ax.set_title("Density Plot")
    ax.legend()
    return save_plot(fig)


def plot_line_chart(df, variables, **kwargs):
    """Create line chart."""
    if len(variables) < 2:
        return None

    x_col, y_col = variables[0], variables[1]
    if x_col not in df.columns or y_col not in df.columns:
        return None

    fig, ax = plt.subplots(figsize=(10, 5))
    sorted_df = df.sort_values(x_col)
    ax.plot(sorted_df[x_col], sorted_df[y_col], marker="o", markersize=3, linewidth=1)
    ax.set_title(f"Line Chart: {y_col} over {x_col}")
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    return save_plot(fig)


def generate_analysis_plot(plot_data):
    """Generate plot based on analysis results."""
    if plot_data is None:
        return None

    plot_type = plot_data.get("type")

    if plot_type == "regression":
        return _plot_regression(plot_data)
    elif plot_type == "ttest":
        return _plot_ttest(plot_data)
    elif plot_type == "correlation":
        return _plot_correlation_matrix(plot_data)
    elif plot_type == "chi_square":
        return _plot_chi_square(plot_data)
    elif plot_type == "anova":
        return _plot_anova(plot_data)
    elif plot_type == "normality":
        return _plot_normality(plot_data)
    elif plot_type == "pca":
        return _plot_pca(plot_data)
    elif plot_type == "survival":
        return _plot_survival(plot_data)
    elif plot_type == "missing":
        return _plot_missing(plot_data)
    elif plot_type == "outliers":
        return _plot_outliers(plot_data)

    return None


def _plot_regression(data):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    x_var = data["independent"][0]
    sns.regplot(x=data["X"][x_var], y=data["y"], ax=axes[0],
                scatter_kws={"alpha": 0.5})
    axes[0].set_title(f"Regression: {data['dependent']} ~ {x_var}")

    residuals = data["model"].resid
    axes[1].scatter(data["model"].fittedvalues, residuals, alpha=0.5)
    axes[1].axhline(y=0, color="r", linestyle="--")
    axes[1].set_xlabel("Fitted Values")
    axes[1].set_ylabel("Residuals")
    axes[1].set_title("Residuals vs Fitted")

    fig.tight_layout()
    return save_plot(fig)


def _plot_ttest(data):
    fig, ax = plt.subplots(figsize=(7, 5))
    plot_df = pd.DataFrame({
        data["names"][0]: data["a"],
        data["names"][1]: data["b"],
    })
    sns.boxplot(data=plot_df, ax=ax, palette="Set2")
    ax.set_title(f"T-Test: {data['names'][0]} vs {data['names'][1]}")
    return save_plot(fig)


def _plot_correlation_matrix(data):
    corr = data["data"]
    fig, ax = plt.subplots(figsize=(max(8, len(corr)), max(6, len(corr) * 0.8)))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax,
                square=True, linewidths=0.5)
    ax.set_title("Correlation Matrix")
    fig.tight_layout()
    return save_plot(fig)


def _plot_chi_square(data):
    table = data["table"]
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(table, annot=True, fmt="d", cmap="YlOrRd", ax=ax)
    ax.set_title("Chi-Square Contingency Table")
    fig.tight_layout()
    return save_plot(fig)


def _plot_anova(data):
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=data["data"], x=data["group"], y=data["dep"], ax=ax, palette="Set2")
    ax.set_title(f"ANOVA: {data['dep']} by {data['group']}")
    fig.tight_layout()
    return save_plot(fig)


def _plot_normality(data):
    variables = data["variables"]
    n = len(variables)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), squeeze=False)
    for i, col in enumerate(variables):
        from scipy import stats as sp_stats
        ax = axes[0][i]
        sp_stats.probplot(data.get("df", pd.DataFrame())[col].dropna() if "df" in data else [], dist="norm", plot=ax)
        ax.set_title(f"Q-Q Plot: {col}")
    fig.tight_layout()
    return save_plot(fig)


def _plot_pca(data):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    var_ratio = data["var_ratio"]
    axes[0].bar(range(1, len(var_ratio) + 1), var_ratio * 100, color="#4e79a7")
    axes[0].plot(range(1, len(var_ratio) + 1), np.cumsum(var_ratio) * 100, "ro-")
    axes[0].set_xlabel("Component")
    axes[0].set_ylabel("% Variance Explained")
    axes[0].set_title("Scree Plot")

    loadings = data["loadings"]
    if loadings.shape[1] >= 2:
        for idx, row in loadings.iterrows():
            axes[1].arrow(0, 0, row.iloc[0], row.iloc[1], head_width=0.02, color="blue")
            axes[1].text(row.iloc[0] * 1.1, row.iloc[1] * 1.1, idx, fontsize=9)
        axes[1].set_xlabel("PC1")
        axes[1].set_ylabel("PC2")
        axes[1].set_title("Loading Plot")
        axes[1].axhline(0, color="gray", linestyle="--", linewidth=0.5)
        axes[1].axvline(0, color="gray", linestyle="--", linewidth=0.5)

    fig.tight_layout()
    return save_plot(fig)


def _plot_survival(data):
    fig, ax = plt.subplots(figsize=(8, 5))
    data["kmf"].plot_survival_function(ax=ax)
    ax.set_title("Kaplan-Meier Survival Curve")
    ax.set_xlabel(data["time_var"])
    ax.set_ylabel("Survival Probability")
    return save_plot(fig)


def _plot_missing(data):
    missing_df = data["data"]
    fig, ax = plt.subplots(figsize=(10, max(5, len(missing_df) * 0.4)))
    missing_counts = missing_df.set_index("Variable")["Missing"].astype(int)
    missing_counts = missing_counts[missing_counts > 0].sort_values(ascending=True)
    if len(missing_counts) == 0:
        ax.text(0.5, 0.5, "No missing values!", ha="center", va="center", fontsize=14)
    else:
        missing_counts.plot(kind="barh", ax=ax, color="#e15759")
        ax.set_title("Missing Values by Variable")
        ax.set_xlabel("Count")
    fig.tight_layout()
    return save_plot(fig)


def _plot_outliers(data):
    from scipy import stats as sp_stats
    variables = data["variables"]
    n = len(variables)
    fig, axes = plt.subplots(1, min(n, 4), figsize=(5 * min(n, 4), 4), squeeze=False)
    for i, col in enumerate(variables[:4]):
        ax = axes[0][i]
        ax.boxplot(data.get("df", pd.DataFrame())[col].dropna() if "df" in data else [])
        ax.set_title(f"Outliers: {col}")
    fig.tight_layout()
    return save_plot(fig)
