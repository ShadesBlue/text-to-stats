"""Groq AI integration for intelligent natural language understanding."""

import json
import os
import re

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")


def ai_parse_command(user_input, columns, df_info):
    """Use Groq AI to interpret a natural language statistical command.

    Falls back to regex parsing if Groq is unavailable.
    """
    if not GROQ_API_KEY:
        return None

    try:
        from groq import Groq

        client = Groq(api_key=GROQ_API_KEY)

        system_prompt = f"""You are a statistical analysis assistant. The user has a dataset with these columns:
{json.dumps(columns)}

Dataset info: {df_info}

Parse the user's natural language request into a JSON object with:
- "analysis_type": one of: descriptive, frequency, crosstab, correlation, regression, logistic_regression, ttest, paired_ttest, one_sample_ttest, anova, two_way_anova, chi_square, mann_whitney, wilcoxon, kruskal_wallis, normality, levene, pca, factor_analysis, reliability, survival, missing, outliers, histogram, boxplot, scatter, bar_chart, pie_chart, heatmap, violin, density, line_chart
- "variables": list of column names from the dataset
- "dependent": dependent variable name (for regression/anova)
- "independent": list of independent variable names (for regression)
- "group_vars": list of grouping variable names (for anova)
- "correlation_type": "pearson", "spearman", or "kendall" (for correlation)
- "test_value": numeric value (for one-sample t-test)
- "time_var": time variable (for survival)
- "event_var": event variable (for survival)
- "explanation": brief explanation of what analysis will be performed

Only include fields that are relevant. Column names MUST exactly match those in the dataset.
Respond with ONLY valid JSON, no markdown formatting."""

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_input},
            ],
            temperature=0.1,
            max_tokens=500,
        )

        content = response.choices[0].message.content.strip()
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content)

        parsed = json.loads(content)
        return parsed

    except Exception:
        return None


def ai_explain_results(analysis_type, result_html, user_command):
    """Use Groq AI to provide a plain-English explanation of results."""
    if not GROQ_API_KEY:
        return None

    try:
        from groq import Groq

        client = Groq(api_key=GROQ_API_KEY)

        # Strip HTML tags for a cleaner prompt
        clean_text = re.sub(r"<[^>]+>", " ", result_html)
        clean_text = re.sub(r"\s+", " ", clean_text).strip()[:2000]

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a statistics professor. Explain statistical results in plain English. "
                        "Be concise but thorough. Mention significance, effect sizes, and practical implications. "
                        "Use 2-4 sentences. Do NOT use markdown formatting."
                    ),
                },
                {
                    "role": "user",
                    "content": f"The user asked: '{user_command}'\n\nAnalysis type: {analysis_type}\n\nResults:\n{clean_text}",
                },
            ],
            temperature=0.3,
            max_tokens=300,
        )

        return response.choices[0].message.content.strip()

    except Exception:
        return None


def ai_suggest_analyses(columns, df_info):
    """Use Groq AI to suggest relevant analyses based on the dataset."""
    if not GROQ_API_KEY:
        return None

    try:
        from groq import Groq

        client = Groq(api_key=GROQ_API_KEY)

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a statistics advisor. Based on the dataset columns and types, "
                        "suggest 5 useful statistical analyses the user could run. "
                        "Return a JSON array of objects with 'command' (the exact command to type) "
                        "and 'description' (one-sentence explanation). Use ONLY valid JSON, no markdown."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Dataset columns: {json.dumps(columns)}\nInfo: {df_info}",
                },
            ],
            temperature=0.5,
            max_tokens=500,
        )

        content = response.choices[0].message.content.strip()
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content)
        return json.loads(content)

    except Exception:
        return None
