# StatSpeak - Text-to-Statistics

A powerful statistical analysis web application that lets users type or speak analysis commands in plain English. Combines features of R, Stata, and SPSS in a beautiful dark-themed web interface, powered by Groq AI.

## Features

### AI-Powered Analysis
- **Smart Command Parsing** - Groq AI understands natural language commands and maps them to the right statistical tests
- **AI Explanations** - Get plain-English interpretations of your results
- **Smart Suggestions** - AI analyzes your dataset and suggests relevant analyses

### Statistical Analyses
- **Descriptive Statistics** - Mean, median, mode, std dev, skewness, kurtosis
- **Frequency Tables** - Counts, percentages, cumulative percentages
- **Cross Tabulation** - Contingency tables with row/column percentages
- **Correlation** - Pearson, Spearman, Kendall with significance tests
- **Linear Regression** - OLS with R-squared, coefficients, p-values, diagnostics
- **Logistic Regression** - Binary logistic with odds ratios
- **T-Tests** - Independent, paired, and one-sample
- **ANOVA** - One-way and two-way with post-hoc tests
- **Chi-Square Test** - Test of independence with Cramer's V
- **Mann-Whitney U** - Non-parametric two-sample test
- **Wilcoxon Signed-Rank** - Non-parametric paired test
- **Kruskal-Wallis** - Non-parametric one-way ANOVA
- **Normality Tests** - Shapiro-Wilk, Kolmogorov-Smirnov
- **Levene's Test** - Homogeneity of variances
- **PCA** - Principal Component Analysis with scree plots
- **Factor Analysis** - Varimax rotation with KMO and Bartlett's test
- **Reliability Analysis** - Cronbach's alpha with item statistics
- **Survival Analysis** - Kaplan-Meier curves
- **Missing Value Analysis** - Complete missing data report
- **Outlier Detection** - IQR-based outlier identification

### Visualizations
- Histograms, boxplots, scatter plots, bar charts, pie charts
- Violin plots, density/KDE plots, heatmaps, line charts
- Auto-generated plots for statistical analyses

### Input Methods
- **Text Input** - Type commands in plain English
- **Voice Input** - Click the microphone and speak your analysis
- **Quick Actions** - One-click buttons for common analyses
- **Variable Sidebar** - Click variables to insert them into commands

### Data Formats
- CSV (.csv)
- Excel (.xlsx, .xls)
- SPSS (.sav)
- Stata (.dta)

## Quick Start

### Local Development

```bash
pip install -r requirements.txt

# Set your Groq API key (optional, enables AI features)
export GROQ_API_KEY=your_key_here

python app.py
# Visit http://localhost:5000
```

### Deploy to Render

1. Push this repo to GitHub
2. Go to [Render Dashboard](https://dashboard.render.com)
3. Click **New > Web Service**
4. Connect your GitHub repo
5. Render will auto-detect the `render.yaml` blueprint
6. Add your `GROQ_API_KEY` environment variable in Render settings
7. Click **Deploy**

### Docker

```bash
docker build -t statspeak .
docker run -p 5000:5000 -e GROQ_API_KEY=your_key_here statspeak
```

## Example Commands

```
describe age
frequency of gender
correlation between height and weight
regression of salary on experience and education
logistic regression of outcome on age and treatment
t-test between score_a and score_b
paired t-test of pre_test and post_test
anova of score by group
chi-square of gender and smoking
histogram of income
boxplot of score by department
scatter of height and weight
heatmap
normality test for age
missing values
outliers of salary
```

## Tech Stack

- **Backend**: Flask, pandas, NumPy, SciPy, scikit-learn, statsmodels, lifelines
- **AI**: Groq (Llama 3.3 70B) for natural language understanding
- **Frontend**: Bootstrap 5, Web Speech API, custom dark theme
- **Visualization**: Matplotlib, Seaborn
- **Deployment**: Render / Docker / Gunicorn
