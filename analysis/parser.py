"""Natural language command parser for statistical analyses."""

import re


ANALYSIS_TYPES = {
    "describe": "descriptive",
    "descriptive": "descriptive",
    "summary": "descriptive",
    "summarize": "descriptive",
    "mean": "descriptive",
    "statistics": "descriptive",
    "frequency": "frequency",
    "freq": "frequency",
    "count": "frequency",
    "crosstab": "crosstab",
    "cross tabulation": "crosstab",
    "contingency": "crosstab",
    "correlation": "correlation",
    "correlate": "correlation",
    "pearson": "correlation",
    "spearman": "correlation",
    "regression": "regression",
    "linear regression": "regression",
    "ols": "regression",
    "predict": "regression",
    "logistic": "logistic_regression",
    "logit": "logistic_regression",
    "logistic regression": "logistic_regression",
    "t-test": "ttest",
    "ttest": "ttest",
    "t test": "ttest",
    "paired t": "paired_ttest",
    "paired t-test": "paired_ttest",
    "paired ttest": "paired_ttest",
    "one sample t": "one_sample_ttest",
    "one-sample t": "one_sample_ttest",
    "anova": "anova",
    "analysis of variance": "anova",
    "one-way anova": "anova",
    "two-way anova": "two_way_anova",
    "chi-square": "chi_square",
    "chi square": "chi_square",
    "chi2": "chi_square",
    "mann-whitney": "mann_whitney",
    "mann whitney": "mann_whitney",
    "wilcoxon": "wilcoxon",
    "kruskal": "kruskal_wallis",
    "kruskal-wallis": "kruskal_wallis",
    "kruskal wallis": "kruskal_wallis",
    "normality": "normality",
    "shapiro": "normality",
    "kolmogorov": "normality",
    "normal test": "normality",
    "histogram": "histogram",
    "hist": "histogram",
    "boxplot": "boxplot",
    "box plot": "boxplot",
    "scatter": "scatter",
    "scatterplot": "scatter",
    "scatter plot": "scatter",
    "bar chart": "bar_chart",
    "bar plot": "bar_chart",
    "barplot": "bar_chart",
    "pie chart": "pie_chart",
    "pie": "pie_chart",
    "heatmap": "heatmap",
    "heat map": "heatmap",
    "pca": "pca",
    "principal component": "pca",
    "factor analysis": "factor_analysis",
    "factor": "factor_analysis",
    "survival": "survival",
    "kaplan": "survival",
    "kaplan-meier": "survival",
    "km curve": "survival",
    "reliability": "reliability",
    "cronbach": "reliability",
    "alpha": "reliability",
    "paired": "paired_ttest",
    "violin": "violin",
    "violin plot": "violin",
    "violinplot": "violin",
    "density": "density",
    "kde": "density",
    "distribution": "density",
    "line chart": "line_chart",
    "line plot": "line_chart",
    "lineplot": "line_chart",
    "missing": "missing",
    "missing values": "missing",
    "na": "missing",
    "outlier": "outliers",
    "outliers": "outliers",
    "detect outliers": "outliers",
    "levene": "levene",
    "homogeneity": "levene",
    "variance test": "levene",
}


def parse_command(command, columns):
    """Parse a natural language command and return analysis type + parameters."""
    cmd = command.lower().strip()
    cmd = re.sub(r"[^\w\s\-.,]", "", cmd)

    analysis_type = None
    for phrase in sorted(ANALYSIS_TYPES.keys(), key=len, reverse=True):
        if phrase in cmd:
            analysis_type = ANALYSIS_TYPES[phrase]
            break

    if analysis_type is None:
        return None, {}

    params = extract_variables(cmd, columns)

    correlation_type = "pearson"
    if "spearman" in cmd:
        correlation_type = "spearman"
    elif "kendall" in cmd:
        correlation_type = "kendall"
    params["correlation_type"] = correlation_type

    if "regression" in cmd or "logistic" in cmd or "logit" in cmd:
        reg_match = re.search(
            r"(?:regression|logistic|logit)\s+(?:of\s+)?(\w+)\s+(?:on|by|with|using)\s+(.+)",
            cmd,
        )
        if reg_match:
            dep_var = find_best_match(reg_match.group(1), columns)
            indep_str = reg_match.group(2)
            indep_vars = [
                v.strip()
                for v in indep_str.replace(" and ", ",").replace("&", ",").split(",")
            ]
            indep_vars = [find_best_match(v, columns) for v in indep_vars if v.strip()]
            indep_vars = [v for v in indep_vars if v is not None]
            if dep_var:
                params["dependent"] = dep_var
            if indep_vars:
                params["independent"] = indep_vars

    if analysis_type in ("anova", "two_way_anova"):
        anova_match = re.search(
            r"(?:anova|analysis of variance)\s+(?:of\s+)?(\w+)\s+(?:by|on|grouped?\s+by)\s+(.+)",
            cmd,
        )
        if anova_match:
            dep_var = find_best_match(anova_match.group(1), columns)
            group_str = anova_match.group(2)
            group_vars = [
                v.strip()
                for v in group_str.replace(" and ", ",").replace("&", ",").split(",")
            ]
            group_vars = [
                find_best_match(v, columns) for v in group_vars if v.strip()
            ]
            group_vars = [v for v in group_vars if v is not None]
            if dep_var:
                params["dependent"] = dep_var
            if group_vars:
                params["group_vars"] = group_vars
            if len(group_vars) >= 2:
                analysis_type = "two_way_anova"

    if analysis_type == "survival":
        surv_match = re.search(
            r"(?:survival|kaplan|km)\s+(?:of\s+|for\s+)?(\w+)\s+(?:by|event|status)\s+(\w+)",
            cmd,
        )
        if surv_match:
            params["time_var"] = find_best_match(surv_match.group(1), columns)
            params["event_var"] = find_best_match(surv_match.group(2), columns)
        group_match = re.search(r"(?:group|grouped?\s+by|by)\s+(\w+)", cmd)
        if group_match and "group_var" not in params:
            params["group_var"] = find_best_match(group_match.group(1), columns)

    if "one.sample" in cmd.replace("-", ".").replace(" ", "."):
        analysis_type = "one_sample_ttest"
        val_match = re.search(r"(?:value|mu|mean)\s*=?\s*([\d.]+)", cmd)
        if val_match:
            params["test_value"] = float(val_match.group(1))

    return analysis_type, params


def extract_variables(cmd, columns):
    """Extract variable names from the command by matching against known columns."""
    col_lower = {c.lower(): c for c in columns}
    found = []

    of_match = re.search(r"(?:of|for|between|compare|comparing)\s+(.+?)(?:\s+(?:on|by|with|using|grouped|vs|versus|against)\s|$)", cmd)
    if of_match:
        var_str = of_match.group(1)
        vars_list = [
            v.strip()
            for v in var_str.replace(" and ", ",").replace("&", ",").replace(" vs ", ",").split(",")
        ]
        for v in vars_list:
            match = find_best_match(v.strip(), columns)
            if match:
                found.append(match)

    by_match = re.search(r"(?:on|by|with|using|grouped\s+by|vs|versus|against)\s+(.+)", cmd)
    if by_match:
        var_str = by_match.group(1)
        vars_list = [
            v.strip()
            for v in var_str.replace(" and ", ",").replace("&", ",").split(",")
        ]
        for v in vars_list:
            match = find_best_match(v.strip(), columns)
            if match:
                found.append(match)

    if not found:
        for word in cmd.split():
            word_clean = word.strip(".,;:!?")
            if word_clean.lower() in col_lower:
                found.append(col_lower[word_clean.lower()])

    found = list(dict.fromkeys(found))

    return {"variables": found}


def find_best_match(term, columns):
    """Find the best matching column name for a given term."""
    term = term.strip().lower()
    col_lower = {c.lower(): c for c in columns}

    if term in col_lower:
        return col_lower[term]

    for col_name, original in col_lower.items():
        if term == col_name.replace("_", " ") or term == col_name.replace("-", " "):
            return original

    for col_name, original in col_lower.items():
        if term in col_name or col_name in term:
            return original

    return None


def get_help_text():
    """Return help text showing available commands."""
    return """
    <h4>Available Commands</h4>
    <table class="table table-sm table-bordered">
        <thead><tr><th>Category</th><th>Commands</th><th>Example</th></tr></thead>
        <tbody>
            <tr><td><b>Descriptive Stats</b></td><td>describe, summary, statistics</td>
                <td><code>describe age</code> or <code>summary of income</code></td></tr>
            <tr><td><b>Frequency</b></td><td>frequency, count</td>
                <td><code>frequency of gender</code></td></tr>
            <tr><td><b>Cross Tabulation</b></td><td>crosstab, contingency</td>
                <td><code>crosstab of gender and education</code></td></tr>
            <tr><td><b>Correlation</b></td><td>correlation, pearson, spearman</td>
                <td><code>correlation between age and income</code></td></tr>
            <tr><td><b>Linear Regression</b></td><td>regression, ols, predict</td>
                <td><code>regression of salary on experience and education</code></td></tr>
            <tr><td><b>Logistic Regression</b></td><td>logistic, logit</td>
                <td><code>logistic regression of outcome on age and treatment</code></td></tr>
            <tr><td><b>T-Test</b></td><td>t-test, ttest</td>
                <td><code>t-test between score_a and score_b</code></td></tr>
            <tr><td><b>Paired T-Test</b></td><td>paired t-test</td>
                <td><code>paired t-test of pre_score and post_score</code></td></tr>
            <tr><td><b>One-Sample T-Test</b></td><td>one sample t-test</td>
                <td><code>one sample t-test of age value=30</code></td></tr>
            <tr><td><b>ANOVA</b></td><td>anova, analysis of variance</td>
                <td><code>anova of score by group</code></td></tr>
            <tr><td><b>Chi-Square</b></td><td>chi-square, chi2</td>
                <td><code>chi-square of gender and smoking</code></td></tr>
            <tr><td><b>Mann-Whitney</b></td><td>mann-whitney</td>
                <td><code>mann-whitney of score by group</code></td></tr>
            <tr><td><b>Kruskal-Wallis</b></td><td>kruskal-wallis</td>
                <td><code>kruskal-wallis of score by group</code></td></tr>
            <tr><td><b>Wilcoxon</b></td><td>wilcoxon</td>
                <td><code>wilcoxon of pre_score and post_score</code></td></tr>
            <tr><td><b>Normality Test</b></td><td>normality, shapiro</td>
                <td><code>normality test for age</code></td></tr>
            <tr><td><b>Levene's Test</b></td><td>levene, homogeneity</td>
                <td><code>levene test of score by group</code></td></tr>
            <tr><td><b>PCA</b></td><td>pca, principal component</td>
                <td><code>pca of var1 and var2 and var3</code></td></tr>
            <tr><td><b>Factor Analysis</b></td><td>factor analysis</td>
                <td><code>factor analysis of q1 and q2 and q3 and q4</code></td></tr>
            <tr><td><b>Reliability</b></td><td>cronbach, reliability, alpha</td>
                <td><code>reliability of q1 and q2 and q3</code></td></tr>
            <tr><td><b>Survival Analysis</b></td><td>survival, kaplan-meier</td>
                <td><code>survival of time by status group treatment</code></td></tr>
            <tr><td><b>Missing Values</b></td><td>missing, na</td>
                <td><code>missing values</code></td></tr>
            <tr><td><b>Outliers</b></td><td>outliers, detect outliers</td>
                <td><code>outliers of income</code></td></tr>
            <tr><td colspan="3"><b>Visualization Commands</b></td></tr>
            <tr><td><b>Histogram</b></td><td>histogram, hist</td>
                <td><code>histogram of age</code></td></tr>
            <tr><td><b>Boxplot</b></td><td>boxplot, box plot</td>
                <td><code>boxplot of score by group</code></td></tr>
            <tr><td><b>Scatter</b></td><td>scatter, scatterplot</td>
                <td><code>scatter of height and weight</code></td></tr>
            <tr><td><b>Bar Chart</b></td><td>bar chart, barplot</td>
                <td><code>bar chart of category</code></td></tr>
            <tr><td><b>Pie Chart</b></td><td>pie chart</td>
                <td><code>pie chart of status</code></td></tr>
            <tr><td><b>Violin Plot</b></td><td>violin, violinplot</td>
                <td><code>violin plot of score by group</code></td></tr>
            <tr><td><b>Density Plot</b></td><td>density, kde</td>
                <td><code>density of income</code></td></tr>
            <tr><td><b>Heatmap</b></td><td>heatmap</td>
                <td><code>heatmap</code> (shows correlation matrix)</td></tr>
            <tr><td><b>Line Chart</b></td><td>line chart, lineplot</td>
                <td><code>line chart of date and sales</code></td></tr>
        </tbody>
    </table>
    <p class="text-muted mt-2">Tip: You can also use the microphone button to speak your command!</p>
    """
