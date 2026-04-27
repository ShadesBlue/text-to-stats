"""Core statistical analysis functions."""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import LabelEncoder
import statsmodels.api as sm
from statsmodels.formula.api import ols as sm_ols
from statsmodels.stats.anova import anova_lm

try:
    from factor_analyzer import FactorAnalyzer
    from factor_analyzer.factor_analyzer import calculate_bartlett_sphericity, calculate_kmo

    HAS_FACTOR = True
except ImportError:
    HAS_FACTOR = False

try:
    from lifelines import KaplanMeierFitter

    HAS_LIFELINES = True
except ImportError:
    HAS_LIFELINES = False


def descriptive_stats(df, variables):
    """Compute descriptive statistics for given variables."""
    if not variables:
        variables = df.select_dtypes(include=[np.number]).columns.tolist()
    if not variables:
        return "<p>No numeric variables found.</p>", None

    cols = [v for v in variables if v in df.columns]
    if not cols:
        return "<p>Variables not found in dataset.</p>", None

    result_parts = []
    for col in cols:
        if df[col].dtype in [np.float64, np.int64, float, int]:
            desc = df[col].describe()
            skew = df[col].skew()
            kurt = df[col].kurtosis()
            missing = df[col].isna().sum()

            result_parts.append(f"""
            <h5>{col}</h5>
            <table class="table table-sm table-bordered w-auto">
                <tr><td>N</td><td>{desc['count']:.0f}</td></tr>
                <tr><td>Mean</td><td>{desc['mean']:.4f}</td></tr>
                <tr><td>Std Dev</td><td>{desc['std']:.4f}</td></tr>
                <tr><td>Min</td><td>{desc['min']:.4f}</td></tr>
                <tr><td>25th Percentile</td><td>{desc['25%']:.4f}</td></tr>
                <tr><td>Median</td><td>{desc['50%']:.4f}</td></tr>
                <tr><td>75th Percentile</td><td>{desc['75%']:.4f}</td></tr>
                <tr><td>Max</td><td>{desc['max']:.4f}</td></tr>
                <tr><td>Skewness</td><td>{skew:.4f}</td></tr>
                <tr><td>Kurtosis</td><td>{kurt:.4f}</td></tr>
                <tr><td>Missing</td><td>{missing}</td></tr>
            </table>
            """)
        else:
            vc = df[col].value_counts()
            mode_val = df[col].mode().iloc[0] if not df[col].mode().empty else "N/A"
            missing = df[col].isna().sum()
            result_parts.append(f"""
            <h5>{col} (Categorical)</h5>
            <table class="table table-sm table-bordered w-auto">
                <tr><td>N</td><td>{df[col].count()}</td></tr>
                <tr><td>Unique Values</td><td>{df[col].nunique()}</td></tr>
                <tr><td>Mode</td><td>{mode_val}</td></tr>
                <tr><td>Missing</td><td>{missing}</td></tr>
            </table>
            <p>Top values: {vc.head(10).to_dict()}</p>
            """)

    return "<h4>Descriptive Statistics</h4>" + "".join(result_parts), None


def frequency_table(df, variables):
    """Create frequency tables for categorical variables."""
    if not variables:
        return "<p>Please specify a variable.</p>", None

    col = variables[0]
    if col not in df.columns:
        return f"<p>Variable '{col}' not found.</p>", None

    vc = df[col].value_counts()
    pct = df[col].value_counts(normalize=True) * 100
    cumulative = pct.cumsum()

    rows = ""
    for val in vc.index:
        rows += f"<tr><td>{val}</td><td>{vc[val]}</td><td>{pct[val]:.1f}%</td><td>{cumulative[val]:.1f}%</td></tr>"

    result = f"""
    <h4>Frequency Table: {col}</h4>
    <table class="table table-sm table-bordered w-auto">
        <thead><tr><th>Value</th><th>Count</th><th>Percent</th><th>Cumulative %</th></tr></thead>
        <tbody>{rows}</tbody>
        <tfoot><tr><td><b>Total</b></td><td><b>{vc.sum()}</b></td><td><b>100%</b></td><td></td></tr></tfoot>
    </table>
    """
    return result, None


def crosstab(df, variables):
    """Create cross-tabulation of two variables."""
    if len(variables) < 2:
        return "<p>Please specify two variables for cross-tabulation.</p>", None

    a, b = variables[0], variables[1]
    if a not in df.columns or b not in df.columns:
        return f"<p>Variables '{a}' or '{b}' not found.</p>", None

    table = pd.crosstab(df[a], df[b], margins=True, margins_name="Total")
    pct_table = pd.crosstab(df[a], df[b], normalize="all") * 100

    result = f"""
    <h4>Cross Tabulation: {a} x {b}</h4>
    <h5>Counts</h5>
    {table.to_html(classes='table table-sm table-bordered w-auto')}
    <h5>Percentages</h5>
    {pct_table.round(1).to_html(classes='table table-sm table-bordered w-auto')}
    """
    return result, None


def correlation_analysis(df, variables, corr_type="pearson"):
    """Compute correlation between variables."""
    if len(variables) < 2:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(num_cols) < 2:
            return "<p>Need at least 2 numeric variables.</p>", None
        variables = num_cols

    cols = [v for v in variables if v in df.columns]
    numeric_cols = [c for c in cols if df[c].dtype in [np.float64, np.int64, float, int]]

    if len(numeric_cols) < 2:
        return "<p>Need at least 2 numeric variables for correlation.</p>", None

    corr_matrix = df[numeric_cols].corr(method=corr_type)

    if len(numeric_cols) == 2:
        a, b = numeric_cols[0], numeric_cols[1]
        clean = df[[a, b]].dropna()
        if corr_type == "pearson":
            r, p = stats.pearsonr(clean[a], clean[b])
        elif corr_type == "spearman":
            r, p = stats.spearmanr(clean[a], clean[b])
        else:
            r, p = stats.kendalltau(clean[a], clean[b])

        result = f"""
        <h4>{corr_type.title()} Correlation</h4>
        <table class="table table-sm table-bordered w-auto">
            <tr><td>Variables</td><td>{a} & {b}</td></tr>
            <tr><td>r</td><td>{r:.4f}</td></tr>
            <tr><td>p-value</td><td>{p:.6f}</td></tr>
            <tr><td>N</td><td>{len(clean)}</td></tr>
            <tr><td>Significant (p < 0.05)</td><td>{'Yes' if p < 0.05 else 'No'}</td></tr>
        </table>
        """
    else:
        result = f"""
        <h4>{corr_type.title()} Correlation Matrix</h4>
        {corr_matrix.round(4).to_html(classes='table table-sm table-bordered w-auto')}
        """

    return result, {"type": "correlation", "data": corr_matrix, "variables": numeric_cols}


def linear_regression(df, dependent, independent):
    """Perform linear regression analysis."""
    if not dependent or not independent:
        return "<p>Please specify dependent and independent variables.</p>", None

    all_vars = [dependent] + independent
    missing_vars = [v for v in all_vars if v not in df.columns]
    if missing_vars:
        return f"<p>Variables not found: {missing_vars}</p>", None

    clean = df[all_vars].dropna()
    if len(clean) < len(independent) + 1:
        return "<p>Not enough observations for regression.</p>", None

    X = clean[independent]
    y = clean[dependent]

    X_const = sm.add_constant(X)
    model = sm.OLS(y, X_const).fit()

    coef_rows = ""
    coef_rows += f"<tr><td>Intercept</td><td>{model.params.iloc[0]:.4f}</td><td>{model.bse.iloc[0]:.4f}</td><td>{model.tvalues.iloc[0]:.4f}</td><td>{model.pvalues.iloc[0]:.6f}</td></tr>"
    for i, var in enumerate(independent):
        idx = i + 1
        coef_rows += f"<tr><td>{var}</td><td>{model.params.iloc[idx]:.4f}</td><td>{model.bse.iloc[idx]:.4f}</td><td>{model.tvalues.iloc[idx]:.4f}</td><td>{model.pvalues.iloc[idx]:.6f}</td></tr>"

    result = f"""
    <h4>Linear Regression</h4>
    <p><b>Dependent Variable:</b> {dependent}</p>
    <p><b>Independent Variables:</b> {', '.join(independent)}</p>

    <h5>Model Summary</h5>
    <table class="table table-sm table-bordered w-auto">
        <tr><td>R-squared</td><td>{model.rsquared:.4f}</td></tr>
        <tr><td>Adjusted R-squared</td><td>{model.rsquared_adj:.4f}</td></tr>
        <tr><td>F-statistic</td><td>{model.fvalue:.4f}</td></tr>
        <tr><td>Prob (F-statistic)</td><td>{model.f_pvalue:.6f}</td></tr>
        <tr><td>N</td><td>{int(model.nobs)}</td></tr>
        <tr><td>AIC</td><td>{model.aic:.2f}</td></tr>
        <tr><td>BIC</td><td>{model.bic:.2f}</td></tr>
    </table>

    <h5>Coefficients</h5>
    <table class="table table-sm table-bordered w-auto">
        <thead><tr><th>Variable</th><th>Coefficient</th><th>Std Error</th><th>t-value</th><th>p-value</th></tr></thead>
        <tbody>{coef_rows}</tbody>
    </table>

    <p><b>Durbin-Watson:</b> {sm.stats.durbin_watson(model.resid):.4f}</p>
    """

    plot_data = {
        "type": "regression",
        "dependent": dependent,
        "independent": independent,
        "model": model,
        "X": clean[independent],
        "y": y,
    }

    return result, plot_data


def logistic_regression_analysis(df, dependent, independent):
    """Perform logistic regression analysis."""
    if not dependent or not independent:
        return "<p>Please specify dependent and independent variables.</p>", None

    all_vars = [dependent] + independent
    missing_vars = [v for v in all_vars if v not in df.columns]
    if missing_vars:
        return f"<p>Variables not found: {missing_vars}</p>", None

    clean = df[all_vars].dropna()

    y = clean[dependent]
    if y.nunique() > 2:
        le = LabelEncoder()
        y = pd.Series(le.fit_transform(y), index=clean.index)
    elif y.dtype == object:
        le = LabelEncoder()
        y = pd.Series(le.fit_transform(y), index=clean.index)

    X = clean[independent]
    for col in X.columns:
        if X[col].dtype == object:
            X = pd.get_dummies(X, columns=[col], drop_first=True)

    X_const = sm.add_constant(X)

    try:
        model = sm.Logit(y, X_const).fit(disp=0)

        coef_rows = ""
        for i, name in enumerate(model.params.index):
            coef_rows += (
                f"<tr><td>{name}</td>"
                f"<td>{model.params.iloc[i]:.4f}</td>"
                f"<td>{model.bse.iloc[i]:.4f}</td>"
                f"<td>{model.tvalues.iloc[i]:.4f}</td>"
                f"<td>{model.pvalues.iloc[i]:.6f}</td>"
                f"<td>{np.exp(model.params.iloc[i]):.4f}</td></tr>"
            )

        result = f"""
        <h4>Logistic Regression</h4>
        <p><b>Dependent Variable:</b> {dependent}</p>
        <p><b>Independent Variables:</b> {', '.join(independent)}</p>

        <h5>Model Summary</h5>
        <table class="table table-sm table-bordered w-auto">
            <tr><td>Pseudo R-squared</td><td>{model.prsquared:.4f}</td></tr>
            <tr><td>Log-Likelihood</td><td>{model.llf:.4f}</td></tr>
            <tr><td>AIC</td><td>{model.aic:.2f}</td></tr>
            <tr><td>BIC</td><td>{model.bic:.2f}</td></tr>
            <tr><td>N</td><td>{int(model.nobs)}</td></tr>
        </table>

        <h5>Coefficients</h5>
        <table class="table table-sm table-bordered w-auto">
            <thead><tr><th>Variable</th><th>Coef</th><th>Std Error</th><th>z-value</th><th>p-value</th><th>Odds Ratio</th></tr></thead>
            <tbody>{coef_rows}</tbody>
        </table>
        """
        return result, None

    except Exception as e:
        return f"<p>Logistic regression error: {str(e)}</p>", None


def ttest_independent(df, variables):
    """Perform independent samples t-test."""
    if len(variables) < 2:
        return "<p>Please specify two variables for t-test.</p>", None

    a, b = variables[0], variables[1]
    if a not in df.columns or b not in df.columns:
        return f"<p>Variables '{a}' or '{b}' not found.</p>", None

    a_data = df[a].dropna()
    b_data = df[b].dropna()

    if not np.issubdtype(a_data.dtype, np.number) or not np.issubdtype(b_data.dtype, np.number):
        return "<p>T-test requires numeric variables.</p>", None

    t_stat, p_val = stats.ttest_ind(a_data, b_data)
    t_equal, p_equal = stats.ttest_ind(a_data, b_data, equal_var=False)
    levene_stat, levene_p = stats.levene(a_data, b_data)

    effect_size = (a_data.mean() - b_data.mean()) / np.sqrt(
        ((len(a_data) - 1) * a_data.std() ** 2 + (len(b_data) - 1) * b_data.std() ** 2)
        / (len(a_data) + len(b_data) - 2)
    )

    result = f"""
    <h4>Independent Samples T-Test</h4>
    <table class="table table-sm table-bordered w-auto">
        <tr><td></td><td><b>{a}</b></td><td><b>{b}</b></td></tr>
        <tr><td>N</td><td>{len(a_data)}</td><td>{len(b_data)}</td></tr>
        <tr><td>Mean</td><td>{a_data.mean():.4f}</td><td>{b_data.mean():.4f}</td></tr>
        <tr><td>Std Dev</td><td>{a_data.std():.4f}</td><td>{b_data.std():.4f}</td></tr>
    </table>

    <h5>Levene's Test for Equality of Variances</h5>
    <table class="table table-sm table-bordered w-auto">
        <tr><td>F</td><td>{levene_stat:.4f}</td></tr>
        <tr><td>p-value</td><td>{levene_p:.6f}</td></tr>
        <tr><td>Equal variances assumed</td><td>{'Yes' if levene_p > 0.05 else 'No'}</td></tr>
    </table>

    <h5>T-Test Results</h5>
    <table class="table table-sm table-bordered w-auto">
        <thead><tr><th></th><th>t</th><th>p-value</th></tr></thead>
        <tr><td>Equal variances assumed</td><td>{t_stat:.4f}</td><td>{p_val:.6f}</td></tr>
        <tr><td>Equal variances not assumed (Welch)</td><td>{t_equal:.4f}</td><td>{p_equal:.6f}</td></tr>
    </table>

    <h5>Effect Size</h5>
    <table class="table table-sm table-bordered w-auto">
        <tr><td>Cohen's d</td><td>{effect_size:.4f}</td></tr>
        <tr><td>Interpretation</td><td>{'Small' if abs(effect_size) < 0.5 else 'Medium' if abs(effect_size) < 0.8 else 'Large'}</td></tr>
    </table>
    """
    return result, {"type": "ttest", "a": a_data, "b": b_data, "names": [a, b]}


def paired_ttest(df, variables):
    """Perform paired samples t-test."""
    if len(variables) < 2:
        return "<p>Please specify two paired variables.</p>", None

    a, b = variables[0], variables[1]
    if a not in df.columns or b not in df.columns:
        return f"<p>Variables '{a}' or '{b}' not found.</p>", None

    clean = df[[a, b]].dropna()
    t_stat, p_val = stats.ttest_rel(clean[a], clean[b])
    diff = clean[a] - clean[b]

    result = f"""
    <h4>Paired Samples T-Test</h4>
    <table class="table table-sm table-bordered w-auto">
        <tr><td></td><td><b>{a}</b></td><td><b>{b}</b></td><td><b>Difference</b></td></tr>
        <tr><td>Mean</td><td>{clean[a].mean():.4f}</td><td>{clean[b].mean():.4f}</td><td>{diff.mean():.4f}</td></tr>
        <tr><td>Std Dev</td><td>{clean[a].std():.4f}</td><td>{clean[b].std():.4f}</td><td>{diff.std():.4f}</td></tr>
        <tr><td>N</td><td colspan="3">{len(clean)}</td></tr>
    </table>
    <h5>Results</h5>
    <table class="table table-sm table-bordered w-auto">
        <tr><td>t-statistic</td><td>{t_stat:.4f}</td></tr>
        <tr><td>p-value</td><td>{p_val:.6f}</td></tr>
        <tr><td>Significant (p < 0.05)</td><td>{'Yes' if p_val < 0.05 else 'No'}</td></tr>
    </table>
    """
    return result, None


def one_sample_ttest(df, variables, test_value=0):
    """Perform one-sample t-test."""
    if not variables:
        return "<p>Please specify a variable.</p>", None

    col = variables[0]
    if col not in df.columns:
        return f"<p>Variable '{col}' not found.</p>", None

    data = df[col].dropna()
    t_stat, p_val = stats.ttest_1samp(data, test_value)

    result = f"""
    <h4>One-Sample T-Test</h4>
    <p>Testing if mean of {col} = {test_value}</p>
    <table class="table table-sm table-bordered w-auto">
        <tr><td>N</td><td>{len(data)}</td></tr>
        <tr><td>Mean</td><td>{data.mean():.4f}</td></tr>
        <tr><td>Std Dev</td><td>{data.std():.4f}</td></tr>
        <tr><td>Test Value</td><td>{test_value}</td></tr>
        <tr><td>t-statistic</td><td>{t_stat:.4f}</td></tr>
        <tr><td>p-value</td><td>{p_val:.6f}</td></tr>
        <tr><td>Significant (p < 0.05)</td><td>{'Yes' if p_val < 0.05 else 'No'}</td></tr>
    </table>
    """
    return result, None


def anova_test(df, dependent, group_vars):
    """Perform one-way ANOVA."""
    if not dependent or not group_vars:
        return "<p>Please specify dependent variable and grouping variable.</p>", None

    dep = dependent
    group = group_vars[0]

    if dep not in df.columns or group not in df.columns:
        return f"<p>Variables not found in dataset.</p>", None

    clean = df[[dep, group]].dropna()
    groups = [g[dep].values for name, g in clean.groupby(group)]

    if len(groups) < 2:
        return "<p>Need at least 2 groups for ANOVA.</p>", None

    f_stat, p_val = stats.f_oneway(*groups)

    group_stats = clean.groupby(group)[dep].agg(["count", "mean", "std"])
    grand_mean = clean[dep].mean()

    ss_between = sum(
        len(g) * (g[dep].mean() - grand_mean) ** 2 for _, g in clean.groupby(group)
    )
    ss_within = sum(
        ((g[dep] - g[dep].mean()) ** 2).sum() for _, g in clean.groupby(group)
    )
    eta_squared = ss_between / (ss_between + ss_within)

    result = f"""
    <h4>One-Way ANOVA</h4>
    <p><b>Dependent:</b> {dep} | <b>Factor:</b> {group}</p>

    <h5>Group Statistics</h5>
    {group_stats.round(4).to_html(classes='table table-sm table-bordered w-auto')}

    <h5>ANOVA Table</h5>
    <table class="table table-sm table-bordered w-auto">
        <tr><td>F-statistic</td><td>{f_stat:.4f}</td></tr>
        <tr><td>p-value</td><td>{p_val:.6f}</td></tr>
        <tr><td>Eta-squared</td><td>{eta_squared:.4f}</td></tr>
        <tr><td>Significant (p < 0.05)</td><td>{'Yes' if p_val < 0.05 else 'No'}</td></tr>
    </table>
    """

    if p_val < 0.05:
        from itertools import combinations
        group_names = clean[group].unique()
        posthoc_rows = ""
        for g1, g2 in combinations(group_names, 2):
            d1 = clean[clean[group] == g1][dep]
            d2 = clean[clean[group] == g2][dep]
            t_val, p_pair = stats.ttest_ind(d1, d2)
            posthoc_rows += f"<tr><td>{g1} vs {g2}</td><td>{t_val:.4f}</td><td>{p_pair:.6f}</td><td>{'*' if p_pair < 0.05 else ''}</td></tr>"

        result += f"""
        <h5>Post-Hoc Pairwise Comparisons</h5>
        <table class="table table-sm table-bordered w-auto">
            <thead><tr><th>Comparison</th><th>t</th><th>p-value</th><th>Sig.</th></tr></thead>
            <tbody>{posthoc_rows}</tbody>
        </table>
        <p class="text-muted">Note: Consider Bonferroni correction for multiple comparisons.</p>
        """

    return result, {"type": "anova", "dep": dep, "group": group, "data": clean}


def two_way_anova_test(df, dependent, group_vars):
    """Perform two-way ANOVA."""
    if not dependent or len(group_vars) < 2:
        return "<p>Please specify dependent variable and two grouping variables.</p>", None

    dep = dependent
    g1, g2 = group_vars[0], group_vars[1]

    if dep not in df.columns or g1 not in df.columns or g2 not in df.columns:
        return "<p>Variables not found in dataset.</p>", None

    clean = df[[dep, g1, g2]].dropna()

    safe_dep = dep.replace(" ", "_")
    safe_g1 = g1.replace(" ", "_")
    safe_g2 = g2.replace(" ", "_")

    rename_map = {dep: safe_dep, g1: safe_g1, g2: safe_g2}
    clean_renamed = clean.rename(columns=rename_map)

    formula = f"{safe_dep} ~ C({safe_g1}) + C({safe_g2}) + C({safe_g1}):C({safe_g2})"
    try:
        model = sm_ols(formula, data=clean_renamed).fit()
        anova_table = anova_lm(model, typ=2)

        result = f"""
        <h4>Two-Way ANOVA</h4>
        <p><b>Dependent:</b> {dep} | <b>Factors:</b> {g1}, {g2}</p>
        <h5>ANOVA Table</h5>
        {anova_table.round(4).to_html(classes='table table-sm table-bordered w-auto')}
        """
        return result, None
    except Exception as e:
        return f"<p>Two-way ANOVA error: {str(e)}</p>", None


def chi_square_test(df, variables):
    """Perform chi-square test of independence."""
    if len(variables) < 2:
        return "<p>Please specify two categorical variables.</p>", None

    a, b = variables[0], variables[1]
    if a not in df.columns or b not in df.columns:
        return f"<p>Variables '{a}' or '{b}' not found.</p>", None

    table = pd.crosstab(df[a], df[b])
    chi2, p, dof, expected = stats.chi2_contingency(table)

    n = table.sum().sum()
    k = min(table.shape)
    cramers_v = np.sqrt(chi2 / (n * (k - 1))) if k > 1 else 0

    result = f"""
    <h4>Chi-Square Test of Independence</h4>
    <p><b>Variables:</b> {a} x {b}</p>

    <h5>Observed Frequencies</h5>
    {table.to_html(classes='table table-sm table-bordered w-auto')}

    <h5>Expected Frequencies</h5>
    {pd.DataFrame(expected, index=table.index, columns=table.columns).round(2).to_html(classes='table table-sm table-bordered w-auto')}

    <h5>Test Results</h5>
    <table class="table table-sm table-bordered w-auto">
        <tr><td>Chi-square</td><td>{chi2:.4f}</td></tr>
        <tr><td>Degrees of Freedom</td><td>{dof}</td></tr>
        <tr><td>p-value</td><td>{p:.6f}</td></tr>
        <tr><td>Cramer's V</td><td>{cramers_v:.4f}</td></tr>
        <tr><td>Significant (p < 0.05)</td><td>{'Yes' if p < 0.05 else 'No'}</td></tr>
    </table>
    """
    return result, {"type": "chi_square", "table": table}


def mann_whitney_test(df, variables):
    """Perform Mann-Whitney U test."""
    if len(variables) < 2:
        return "<p>Please specify two variables.</p>", None

    a, b = variables[0], variables[1]
    if a not in df.columns or b not in df.columns:
        return f"<p>Variables '{a}' or '{b}' not found.</p>", None

    a_data = df[a].dropna()
    b_data = df[b].dropna()

    u_stat, p_val = stats.mannwhitneyu(a_data, b_data, alternative="two-sided")

    result = f"""
    <h4>Mann-Whitney U Test</h4>
    <table class="table table-sm table-bordered w-auto">
        <tr><td></td><td><b>{a}</b></td><td><b>{b}</b></td></tr>
        <tr><td>N</td><td>{len(a_data)}</td><td>{len(b_data)}</td></tr>
        <tr><td>Median</td><td>{a_data.median():.4f}</td><td>{b_data.median():.4f}</td></tr>
        <tr><td>Mean Rank</td><td>-</td><td>-</td></tr>
    </table>
    <h5>Results</h5>
    <table class="table table-sm table-bordered w-auto">
        <tr><td>U-statistic</td><td>{u_stat:.4f}</td></tr>
        <tr><td>p-value</td><td>{p_val:.6f}</td></tr>
        <tr><td>Significant (p < 0.05)</td><td>{'Yes' if p_val < 0.05 else 'No'}</td></tr>
    </table>
    """
    return result, None


def wilcoxon_test(df, variables):
    """Perform Wilcoxon signed-rank test."""
    if len(variables) < 2:
        return "<p>Please specify two paired variables.</p>", None

    a, b = variables[0], variables[1]
    if a not in df.columns or b not in df.columns:
        return f"<p>Variables not found.</p>", None

    clean = df[[a, b]].dropna()
    w_stat, p_val = stats.wilcoxon(clean[a], clean[b])

    result = f"""
    <h4>Wilcoxon Signed-Rank Test</h4>
    <table class="table table-sm table-bordered w-auto">
        <tr><td>W-statistic</td><td>{w_stat:.4f}</td></tr>
        <tr><td>p-value</td><td>{p_val:.6f}</td></tr>
        <tr><td>N</td><td>{len(clean)}</td></tr>
        <tr><td>Significant (p < 0.05)</td><td>{'Yes' if p_val < 0.05 else 'No'}</td></tr>
    </table>
    """
    return result, None


def kruskal_wallis_test(df, variables):
    """Perform Kruskal-Wallis H test."""
    if len(variables) < 2:
        return "<p>Please specify variables.</p>", None

    groups = [df[v].dropna().values for v in variables if v in df.columns]
    if len(groups) < 2:
        return "<p>Need at least 2 groups.</p>", None

    h_stat, p_val = stats.kruskal(*groups)

    result = f"""
    <h4>Kruskal-Wallis H Test</h4>
    <table class="table table-sm table-bordered w-auto">
        <tr><td>H-statistic</td><td>{h_stat:.4f}</td></tr>
        <tr><td>p-value</td><td>{p_val:.6f}</td></tr>
        <tr><td>Number of groups</td><td>{len(groups)}</td></tr>
        <tr><td>Significant (p < 0.05)</td><td>{'Yes' if p_val < 0.05 else 'No'}</td></tr>
    </table>
    """
    return result, None


def normality_test(df, variables):
    """Perform normality tests."""
    if not variables:
        variables = df.select_dtypes(include=[np.number]).columns.tolist()[:5]

    cols = [v for v in variables if v in df.columns and np.issubdtype(df[v].dtype, np.number)]
    if not cols:
        return "<p>No numeric variables found.</p>", None

    rows = ""
    for col in cols:
        data = df[col].dropna()
        if len(data) < 3:
            continue

        if len(data) <= 5000:
            sw_stat, sw_p = stats.shapiro(data)
        else:
            sw_stat, sw_p = "N/A (n>5000)", "N/A"

        ks_stat, ks_p = stats.kstest(data, "norm", args=(data.mean(), data.std()))

        skew = data.skew()
        kurt = data.kurtosis()

        rows += f"""
        <tr>
            <td>{col}</td>
            <td>{sw_stat if isinstance(sw_stat, str) else f'{sw_stat:.4f}'}</td>
            <td>{sw_p if isinstance(sw_p, str) else f'{sw_p:.6f}'}</td>
            <td>{ks_stat:.4f}</td>
            <td>{ks_p:.6f}</td>
            <td>{skew:.4f}</td>
            <td>{kurt:.4f}</td>
        </tr>
        """

    result = f"""
    <h4>Normality Tests</h4>
    <table class="table table-sm table-bordered w-auto">
        <thead>
            <tr><th>Variable</th><th>Shapiro-Wilk W</th><th>SW p-value</th>
                <th>K-S Statistic</th><th>KS p-value</th><th>Skewness</th><th>Kurtosis</th></tr>
        </thead>
        <tbody>{rows}</tbody>
    </table>
    <p class="text-muted">Shapiro-Wilk: p > 0.05 suggests normality. K-S test compares to normal distribution.</p>
    """
    return result, {"type": "normality", "variables": cols}


def levene_test(df, variables):
    """Perform Levene's test for homogeneity of variances."""
    if len(variables) < 2:
        return "<p>Please specify at least two variables.</p>", None

    groups = [df[v].dropna().values for v in variables if v in df.columns]
    if len(groups) < 2:
        return "<p>Need at least 2 groups.</p>", None

    stat, p_val = stats.levene(*groups)

    result = f"""
    <h4>Levene's Test for Equality of Variances</h4>
    <table class="table table-sm table-bordered w-auto">
        <tr><td>Levene's F</td><td>{stat:.4f}</td></tr>
        <tr><td>p-value</td><td>{p_val:.6f}</td></tr>
        <tr><td>Equal variances</td><td>{'Yes (p > 0.05)' if p_val > 0.05 else 'No (p <= 0.05)'}</td></tr>
    </table>
    """
    return result, None


def pca_analysis(df, variables):
    """Perform Principal Component Analysis."""
    if not variables:
        variables = df.select_dtypes(include=[np.number]).columns.tolist()

    cols = [v for v in variables if v in df.columns and np.issubdtype(df[v].dtype, np.number)]
    if len(cols) < 2:
        return "<p>Need at least 2 numeric variables for PCA.</p>", None

    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    clean = df[cols].dropna()
    scaler = StandardScaler()
    scaled = scaler.fit_transform(clean)

    pca = PCA()
    pca.fit(scaled)

    var_ratio = pca.explained_variance_ratio_
    cum_var = np.cumsum(var_ratio)

    comp_rows = ""
    for i, (var, cum) in enumerate(zip(var_ratio, cum_var)):
        comp_rows += f"<tr><td>PC{i+1}</td><td>{pca.explained_variance_[i]:.4f}</td><td>{var*100:.2f}%</td><td>{cum*100:.2f}%</td></tr>"

    loadings = pd.DataFrame(
        pca.components_.T,
        columns=[f"PC{i+1}" for i in range(len(cols))],
        index=cols,
    )

    result = f"""
    <h4>Principal Component Analysis</h4>
    <p><b>Variables:</b> {', '.join(cols)}</p>

    <h5>Variance Explained</h5>
    <table class="table table-sm table-bordered w-auto">
        <thead><tr><th>Component</th><th>Eigenvalue</th><th>% Variance</th><th>Cumulative %</th></tr></thead>
        <tbody>{comp_rows}</tbody>
    </table>

    <h5>Component Loadings</h5>
    {loadings.round(4).to_html(classes='table table-sm table-bordered w-auto')}
    """
    return result, {"type": "pca", "var_ratio": var_ratio, "loadings": loadings}


def factor_analysis_test(df, variables):
    """Perform Factor Analysis."""
    if not HAS_FACTOR:
        return "<p>factor_analyzer package not installed.</p>", None

    if not variables:
        variables = df.select_dtypes(include=[np.number]).columns.tolist()

    cols = [v for v in variables if v in df.columns and np.issubdtype(df[v].dtype, np.number)]
    if len(cols) < 3:
        return "<p>Need at least 3 numeric variables for factor analysis.</p>", None

    clean = df[cols].dropna()

    try:
        chi2, p = calculate_bartlett_sphericity(clean)
        kmo_all, kmo_model = calculate_kmo(clean)
    except Exception:
        chi2, p, kmo_model = "N/A", "N/A", "N/A"

    n_factors = min(3, len(cols) - 1)
    fa = FactorAnalyzer(n_factors=n_factors, rotation="varimax")
    fa.fit(clean)

    loadings = pd.DataFrame(
        fa.loadings_,
        columns=[f"Factor{i+1}" for i in range(n_factors)],
        index=cols,
    )

    var = fa.get_factor_variance()
    var_df = pd.DataFrame(
        var,
        index=["SS Loadings", "Proportion Var", "Cumulative Var"],
        columns=[f"Factor{i+1}" for i in range(n_factors)],
    )

    result = f"""
    <h4>Factor Analysis (Varimax Rotation)</h4>
    <p><b>Variables:</b> {', '.join(cols)} | <b>Factors:</b> {n_factors}</p>

    <h5>Adequacy Tests</h5>
    <table class="table table-sm table-bordered w-auto">
        <tr><td>Bartlett's Test Chi-Square</td><td>{chi2 if isinstance(chi2, str) else f'{chi2:.4f}'}</td></tr>
        <tr><td>Bartlett's p-value</td><td>{p if isinstance(p, str) else f'{p:.6f}'}</td></tr>
        <tr><td>KMO</td><td>{kmo_model if isinstance(kmo_model, str) else f'{kmo_model:.4f}'}</td></tr>
    </table>

    <h5>Factor Loadings</h5>
    {loadings.round(4).to_html(classes='table table-sm table-bordered w-auto')}

    <h5>Variance Explained</h5>
    {var_df.round(4).to_html(classes='table table-sm table-bordered w-auto')}
    """
    return result, None


def reliability_analysis(df, variables):
    """Compute Cronbach's alpha for reliability analysis."""
    if not variables:
        return "<p>Please specify variables for reliability analysis.</p>", None

    cols = [v for v in variables if v in df.columns and np.issubdtype(df[v].dtype, np.number)]
    if len(cols) < 2:
        return "<p>Need at least 2 numeric variables.</p>", None

    clean = df[cols].dropna()
    k = len(cols)
    item_vars = clean.var(axis=0, ddof=1)
    total_var = clean.sum(axis=1).var(ddof=1)

    alpha = (k / (k - 1)) * (1 - item_vars.sum() / total_var)

    item_rows = ""
    for col in cols:
        remaining = [c for c in cols if c != col]
        remaining_df = clean[remaining]
        k_r = len(remaining)
        iv = remaining_df.var(axis=0, ddof=1)
        tv = remaining_df.sum(axis=1).var(ddof=1)
        alpha_if_deleted = (k_r / (k_r - 1)) * (1 - iv.sum() / tv) if k_r > 1 else 0
        corr_with_total = clean[col].corr(clean[remaining].sum(axis=1))
        item_rows += f"<tr><td>{col}</td><td>{clean[col].mean():.4f}</td><td>{clean[col].std():.4f}</td><td>{corr_with_total:.4f}</td><td>{alpha_if_deleted:.4f}</td></tr>"

    result = f"""
    <h4>Reliability Analysis</h4>
    <p><b>Variables:</b> {', '.join(cols)}</p>

    <h5>Overall</h5>
    <table class="table table-sm table-bordered w-auto">
        <tr><td>Cronbach's Alpha</td><td>{alpha:.4f}</td></tr>
        <tr><td>Number of Items</td><td>{k}</td></tr>
        <tr><td>N</td><td>{len(clean)}</td></tr>
    </table>

    <h5>Item Statistics</h5>
    <table class="table table-sm table-bordered w-auto">
        <thead><tr><th>Item</th><th>Mean</th><th>Std Dev</th><th>Item-Total r</th><th>Alpha if Deleted</th></tr></thead>
        <tbody>{item_rows}</tbody>
    </table>
    """
    return result, None


def survival_analysis(df, params):
    """Perform Kaplan-Meier survival analysis."""
    if not HAS_LIFELINES:
        return "<p>lifelines package not installed.</p>", None

    time_var = params.get("time_var")
    event_var = params.get("event_var")
    variables = params.get("variables", [])

    if not time_var and len(variables) >= 1:
        time_var = variables[0]
    if not event_var and len(variables) >= 2:
        event_var = variables[1]

    if not time_var or not event_var:
        return "<p>Please specify time and event variables (e.g., 'survival of time by status').</p>", None

    if time_var not in df.columns or event_var not in df.columns:
        return f"<p>Variables '{time_var}' or '{event_var}' not found.</p>", None

    clean = df[[time_var, event_var]].dropna()
    kmf = KaplanMeierFitter()
    kmf.fit(clean[time_var], event_observed=clean[event_var])

    median_survival = kmf.median_survival_time_

    result = f"""
    <h4>Kaplan-Meier Survival Analysis</h4>
    <table class="table table-sm table-bordered w-auto">
        <tr><td>Time Variable</td><td>{time_var}</td></tr>
        <tr><td>Event Variable</td><td>{event_var}</td></tr>
        <tr><td>N</td><td>{len(clean)}</td></tr>
        <tr><td>Events</td><td>{int(clean[event_var].sum())}</td></tr>
        <tr><td>Median Survival Time</td><td>{median_survival:.4f}</td></tr>
    </table>
    """

    return result, {"type": "survival", "kmf": kmf, "time_var": time_var, "event_var": event_var}


def missing_value_analysis(df, variables):
    """Analyze missing values in the dataset."""
    if variables:
        cols = [v for v in variables if v in df.columns]
    else:
        cols = df.columns.tolist()

    missing_data = []
    for col in cols:
        n_missing = df[col].isna().sum()
        pct_missing = (n_missing / len(df)) * 100
        missing_data.append({"Variable": col, "Missing": n_missing, "Percent": f"{pct_missing:.1f}%", "Valid": len(df) - n_missing})

    missing_df = pd.DataFrame(missing_data)

    result = f"""
    <h4>Missing Value Analysis</h4>
    <p><b>Total Observations:</b> {len(df)}</p>
    {missing_df.to_html(classes='table table-sm table-bordered w-auto', index=False)}
    """
    return result, {"type": "missing", "data": missing_df}


def outlier_detection(df, variables):
    """Detect outliers using IQR method."""
    if not variables:
        variables = df.select_dtypes(include=[np.number]).columns.tolist()

    cols = [v for v in variables if v in df.columns and np.issubdtype(df[v].dtype, np.number)]
    if not cols:
        return "<p>No numeric variables found.</p>", None

    rows = ""
    for col in cols:
        data = df[col].dropna()
        q1 = data.quantile(0.25)
        q3 = data.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        n_outliers = ((data < lower) | (data > upper)).sum()
        pct = (n_outliers / len(data)) * 100

        rows += f"<tr><td>{col}</td><td>{q1:.4f}</td><td>{q3:.4f}</td><td>{iqr:.4f}</td><td>{lower:.4f}</td><td>{upper:.4f}</td><td>{n_outliers}</td><td>{pct:.1f}%</td></tr>"

    result = f"""
    <h4>Outlier Detection (IQR Method)</h4>
    <table class="table table-sm table-bordered w-auto">
        <thead><tr><th>Variable</th><th>Q1</th><th>Q3</th><th>IQR</th><th>Lower Fence</th><th>Upper Fence</th><th>Outliers</th><th>%</th></tr></thead>
        <tbody>{rows}</tbody>
    </table>
    """
    return result, {"type": "outliers", "variables": cols}
