"""StatSpeak - Statistical Analysis Web Application.

A powerful statistical software that lets users type or speak
analysis commands in plain English and get professional results.
"""

import os
import uuid

import numpy as np
import pandas as pd
import pyreadstat
from flask import Flask, flash, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

from analysis.parser import get_help_text, parse_command
from analysis.statistics import (
    anova_test,
    chi_square_test,
    correlation_analysis,
    crosstab,
    descriptive_stats,
    factor_analysis_test,
    frequency_table,
    kruskal_wallis_test,
    levene_test,
    linear_regression,
    logistic_regression_analysis,
    mann_whitney_test,
    missing_value_analysis,
    normality_test,
    one_sample_ttest,
    outlier_detection,
    paired_ttest,
    pca_analysis,
    reliability_analysis,
    survival_analysis,
    ttest_independent,
    two_way_anova_test,
    wilcoxon_test,
)
from analysis.visualization import (
    generate_analysis_plot,
    plot_bar_chart,
    plot_boxplot,
    plot_density,
    plot_heatmap,
    plot_histogram,
    plot_line_chart,
    plot_pie_chart,
    plot_scatter,
    plot_violin,
)

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "statspeak-dev-key-change-in-prod")

UPLOAD_FOLDER = "uploads"
RESULT_FOLDER = "static/results"
MAX_CONTENT_LENGTH = 50 * 1024 * 1024  # 50MB
ALLOWED_EXTENSIONS = {"csv", "xlsx", "xls", "sav", "dta"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

# In-memory storage for sessions
DATA_STORE = {}
HISTORY_STORE = {}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def load_file(path, filename):
    """Load a data file into a pandas DataFrame."""
    ext = filename.rsplit(".", 1)[1].lower()

    if ext == "csv":
        return pd.read_csv(path)
    elif ext in ("xlsx", "xls"):
        return pd.read_excel(path)
    elif ext == "sav":
        df, _ = pyreadstat.read_sav(path)
        return df
    elif ext == "dta":
        df, _ = pyreadstat.read_dta(path)
        return df
    else:
        raise ValueError(f"Unsupported format: {ext}")


def get_column_info(df):
    """Get column names and types for the sidebar."""
    info = []
    for col in df.columns:
        if np.issubdtype(df[col].dtype, np.number):
            dtype = "numeric"
        elif np.issubdtype(df[col].dtype, np.datetime64):
            dtype = "datetime"
        else:
            dtype = "categorical"
        info.append({"name": col, "dtype": dtype})
    return info


VISUALIZATION_COMMANDS = {
    "histogram": plot_histogram,
    "boxplot": plot_boxplot,
    "scatter": plot_scatter,
    "bar_chart": plot_bar_chart,
    "pie_chart": plot_pie_chart,
    "heatmap": plot_heatmap,
    "violin": plot_violin,
    "density": plot_density,
    "line_chart": plot_line_chart,
}

ANALYSIS_COMMANDS = {
    "descriptive": lambda df, p: descriptive_stats(df, p.get("variables", [])),
    "frequency": lambda df, p: frequency_table(df, p.get("variables", [])),
    "crosstab": lambda df, p: crosstab(df, p.get("variables", [])),
    "correlation": lambda df, p: correlation_analysis(
        df, p.get("variables", []), p.get("correlation_type", "pearson")
    ),
    "regression": lambda df, p: linear_regression(
        df, p.get("dependent"), p.get("independent", [])
    ),
    "logistic_regression": lambda df, p: logistic_regression_analysis(
        df, p.get("dependent"), p.get("independent", [])
    ),
    "ttest": lambda df, p: ttest_independent(df, p.get("variables", [])),
    "paired_ttest": lambda df, p: paired_ttest(df, p.get("variables", [])),
    "one_sample_ttest": lambda df, p: one_sample_ttest(
        df, p.get("variables", []), p.get("test_value", 0)
    ),
    "anova": lambda df, p: anova_test(
        df, p.get("dependent"), p.get("group_vars", [])
    ),
    "two_way_anova": lambda df, p: two_way_anova_test(
        df, p.get("dependent"), p.get("group_vars", [])
    ),
    "chi_square": lambda df, p: chi_square_test(df, p.get("variables", [])),
    "mann_whitney": lambda df, p: mann_whitney_test(df, p.get("variables", [])),
    "wilcoxon": lambda df, p: wilcoxon_test(df, p.get("variables", [])),
    "kruskal_wallis": lambda df, p: kruskal_wallis_test(df, p.get("variables", [])),
    "normality": lambda df, p: normality_test(df, p.get("variables", [])),
    "levene": lambda df, p: levene_test(df, p.get("variables", [])),
    "pca": lambda df, p: pca_analysis(df, p.get("variables", [])),
    "factor_analysis": lambda df, p: factor_analysis_test(df, p.get("variables", [])),
    "reliability": lambda df, p: reliability_analysis(df, p.get("variables", [])),
    "survival": lambda df, p: survival_analysis(df, p),
    "missing": lambda df, p: missing_value_analysis(df, p.get("variables", [])),
    "outliers": lambda df, p: outlier_detection(df, p.get("variables", [])),
}


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files.get("file")
        if not file or file.filename == "":
            flash("No file selected.", "warning")
            return redirect(url_for("index"))

        if not allowed_file(file.filename):
            flash("Unsupported file format. Use CSV, Excel, SPSS, or Stata files.", "danger")
            return redirect(url_for("index"))

        filename = secure_filename(file.filename)
        path = os.path.join(UPLOAD_FOLDER, f"{uuid.uuid4().hex}_{filename}")
        file.save(path)

        try:
            df = load_file(path, filename)
        except Exception as e:
            flash(f"Error reading file: {str(e)}", "danger")
            return redirect(url_for("index"))
        finally:
            if os.path.exists(path):
                os.remove(path)

        session_id = str(uuid.uuid4())
        DATA_STORE[session_id] = df
        HISTORY_STORE[session_id] = []

        return redirect(url_for("analyze", sid=session_id))

    return render_template("index.html")


@app.route("/analyze/<sid>", methods=["GET", "POST"])
def analyze(sid):
    df = DATA_STORE.get(sid)
    if df is None:
        flash("Session expired. Please upload your dataset again.", "warning")
        return redirect(url_for("index"))

    columns = get_column_info(df)
    preview_html = df.head(100).to_html(
        classes="table table-sm table-striped table-hover",
        index=False,
        max_cols=20,
        max_rows=100,
    )

    result = None
    plot_url = None
    error = None
    command = None
    history = HISTORY_STORE.get(sid, [])

    if request.method == "POST":
        command = request.form.get("command", "").strip()
        if not command:
            error = "Please enter a command."
        else:
            if sid not in HISTORY_STORE:
                HISTORY_STORE[sid] = []
            HISTORY_STORE[sid].insert(0, command)
            if len(HISTORY_STORE[sid]) > 20:
                HISTORY_STORE[sid] = HISTORY_STORE[sid][:20]
            history = HISTORY_STORE[sid]

            try:
                analysis_type, params = parse_command(command, df.columns.tolist())

                if analysis_type is None:
                    error = (
                        "Command not recognized. Click 'Show available commands' "
                        "below the input for a list of supported analyses."
                    )
                elif analysis_type in VISUALIZATION_COMMANDS:
                    variables = params.get("variables", [])
                    plot_url = VISUALIZATION_COMMANDS[analysis_type](df, variables)
                    if plot_url:
                        result = f"<h4>{analysis_type.replace('_', ' ').title()}</h4><p>Plot generated successfully.</p>"
                    else:
                        error = f"Could not generate {analysis_type}. Check your variables."
                elif analysis_type in ANALYSIS_COMMANDS:
                    result, plot_data = ANALYSIS_COMMANDS[analysis_type](df, params)
                    if plot_data is not None:
                        plot_url = generate_analysis_plot(plot_data)
                else:
                    error = f"Analysis type '{analysis_type}' is not yet implemented."

            except Exception as e:
                error = f"Analysis error: {str(e)}"

    return render_template(
        "analyze.html",
        columns=columns,
        shape=df.shape,
        preview=preview_html,
        result=result,
        plot=plot_url,
        error=error,
        command=command,
        help_text=get_help_text(),
        history=history,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
