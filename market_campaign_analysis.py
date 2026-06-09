"""
Market Campaign Analysis - PPC Campaign Performance Comparison
Analyzes advertising performance across platforms to identify the most effective channel
"""

import re
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
from scipy.stats import chi2_contingency


# ============================================================================
# 1. SETUP & DATA LOADING
# ============================================================================

def load_dataset(path):
    """Load dataset from Excel or CSV file."""
    return pd.read_excel(path) if str(path).endswith('.xlsx') else pd.read_csv(path)


DATA_DIR = Path('data')
DATA_DIR.mkdir(exist_ok=True)

# Find available data files
data_files = [f for f in glob.glob(str(DATA_DIR / '**' / '*'), recursive=True) 
              if f.lower().endswith(('.csv', '.xlsx', '.xls'))]

if not data_files:
    raise FileNotFoundError('No CSV or Excel file found in data directory.')

raw_df = load_dataset(data_files[0])
print(f'Dataset loaded: {raw_df.shape[0]:,} rows, {raw_df.shape[1]:,} columns')


# ============================================================================
# 2. DATA CLEANING & STANDARDIZATION
# ============================================================================

def snake_case(col):
    """Convert column name to snake_case."""
    col = str(col).strip().lower()
    col = re.sub(r'[%()/$-]+', ' ', col)
    col = re.sub(r'[^a-z0-9]+', '_', col)
    return re.sub(r'_+', '_', col).strip('_')


def clean_numeric(series):
    """Clean and convert numeric columns."""
    if series is None:
        return pd.Series(dtype='float64')
    return (series.astype(str)
            .str.replace(',', '', regex=False)
            .str.replace('$', '', regex=False)
            .str.replace('%', '', regex=False)
            .str.strip()
            .replace({'nan': np.nan, 'None': np.nan, '': np.nan})
            .pipe(pd.to_numeric, errors='coerce'))


def safe_divide(numerator, denominator):
    """Safely divide two series, handling division by zero."""
    num = pd.Series(numerator, dtype='float64')
    denom = pd.Series(denominator, dtype='float64')
    return np.where(denom > 0, num / denom, np.nan)


# Standardize column names
df_raw = raw_df.copy()
df_raw.columns = [snake_case(c) for c in df_raw.columns]

# Define column mappings (adapt based on actual dataset structure)
mapped_cols = {
    'platform': 'platform',
    'views': 'impressions',
    'clicks': 'clicks',
    'conversions': 'conversions',
    'spend': 'spend',
    'revenue': 'revenue',
}

# Build clean analysis dataframe
required_base = ['platform', 'clicks', 'conversions']
missing_required = [c for c in required_base if mapped_cols.get(c) is None]

if missing_required:
    raise ValueError(f'Missing required columns: {missing_required}')

analysis_df = pd.DataFrame()
analysis_df['platform'] = df_raw[mapped_cols['platform']].astype(str).str.strip().str.title()
analysis_df['clicks'] = clean_numeric(df_raw[mapped_cols['clicks']])
analysis_df['conversions'] = clean_numeric(df_raw[mapped_cols['conversions']])
analysis_df['views'] = clean_numeric(df_raw[mapped_cols.get('views')]) if mapped_cols.get('views') else np.nan
analysis_df['spend'] = clean_numeric(df_raw[mapped_cols.get('spend')]) if mapped_cols.get('spend') else np.nan
analysis_df['revenue'] = clean_numeric(df_raw[mapped_cols.get('revenue')]) if mapped_cols.get('revenue') else np.nan

# Drop rows with missing critical values
analysis_df = analysis_df.replace([np.inf, -np.inf], np.nan)
analysis_df = analysis_df.dropna(subset=['platform', 'clicks', 'conversions'])

print(f'Clean dataset: {analysis_df.shape[0]:,} rows')


# ============================================================================
# 3. FEATURE ENGINEERING - CALCULATE KPIs
# ============================================================================

analysis_df['ctr'] = safe_divide(analysis_df['clicks'], analysis_df['views'])
analysis_df['conversion_rate'] = safe_divide(analysis_df['conversions'], analysis_df['clicks'])
analysis_df['cpc'] = safe_divide(analysis_df['spend'], analysis_df['clicks'])
analysis_df['cpa'] = safe_divide(analysis_df['spend'], analysis_df['conversions'])
analysis_df['cpm'] = safe_divide(analysis_df['spend'], analysis_df['views']) * 1000
analysis_df['roas'] = safe_divide(analysis_df['revenue'], analysis_df['spend'])
analysis_df['roi'] = safe_divide(analysis_df['revenue'] - analysis_df['spend'], analysis_df['spend'])

analysis_df = analysis_df.replace([np.inf, -np.inf], np.nan)


# ============================================================================
# 4. PLATFORM-LEVEL AGGREGATION
# ============================================================================

summary = (analysis_df
    .groupby('platform', as_index=False)
    .agg(
        campaign_count=('platform', 'size'),
        views=('views', 'sum'),
        clicks=('clicks', 'sum'),
        conversions=('conversions', 'sum'),
        spend=('spend', 'sum'),
        revenue=('revenue', 'sum')
    ))

summary['ctr'] = safe_divide(summary['clicks'], summary['views'])
summary['conversion_rate'] = safe_divide(summary['conversions'], summary['clicks'])
summary['cpc'] = safe_divide(summary['spend'], summary['clicks'])
summary['cpa'] = safe_divide(summary['spend'], summary['conversions'])
summary['cpm'] = safe_divide(summary['spend'], summary['views']) * 1000
summary['roas'] = safe_divide(summary['revenue'], summary['spend'])
summary['roi'] = safe_divide(summary['revenue'] - summary['spend'], summary['spend'])

summary = summary.replace([np.inf, -np.inf], np.nan)

print('\nPlatform Summary:')
print(summary.sort_values('conversions', ascending=False))


# ============================================================================
# 5. VISUALIZATION - KEY ANALYSES
# ============================================================================

# Campaign count by platform
platform_counts = analysis_df['platform'].value_counts().reset_index()
platform_counts.columns = ['platform', 'campaign_count']

fig = px.bar(platform_counts, y='platform', x='campaign_count', orientation='h',
    title='Campaign Records by Platform', color='campaign_count', color_continuous_scale='Teal')
fig.update_layout(yaxis={'categoryorder': 'total ascending'}, height=500)
fig.show()

# Ad spend by platform
fig = px.bar(summary.sort_values('spend', ascending=True), y='platform', x='spend', orientation='h',
    title='Total Ad Spend by Platform', text='spend', color='spend', color_continuous_scale='Reds')
fig.update_traces(texttemplate='₹%{text:,.0f}', textposition='outside')
fig.update_layout(xaxis_title='Spend', yaxis_title='', height=500)
fig.show()

# Clicks vs Conversions
click_conv = summary.melt(id_vars='platform', value_vars=['clicks', 'conversions'],
    var_name='metric', value_name='value')

fig = px.bar(click_conv, x='platform', y='value', color='metric', barmode='group', text='value',
    title='Clicks vs Conversions by Platform',
    color_discrete_map={'clicks': '#00A9FF', 'conversions': '#FFB000'})
fig.update_traces(texttemplate='%{text:,.0f}', textposition='outside')
fig.update_layout(xaxis_title='Platform', yaxis_title='Count', height=550)
fig.show()

# CTR and Conversion Rate
rate_data = summary.melt(id_vars='platform', value_vars=['ctr', 'conversion_rate'],
    var_name='metric', value_name='rate')

fig = px.bar(rate_data, x='platform', y='rate', color='metric', barmode='group', text='rate',
    title='CTR and Conversion Rate by Platform',
    color_discrete_map={'ctr': '#4C78A8', 'conversion_rate': '#F58518'})
fig.update_traces(texttemplate='%{text:.2%}', textposition='outside')
fig.update_layout(yaxis_tickformat='.0%', xaxis_title='Platform', yaxis_title='Rate', height=550)
fig.show()

# Cost per Click vs Cost per Acquisition
cost_data = summary.melt(id_vars='platform', value_vars=['cpc', 'cpa'],
    var_name='metric', value_name='cost')

fig = px.bar(cost_data, x='platform', y='cost', color='metric', barmode='group', text='cost',
    title='Cost per Click vs Cost per Acquisition',
    color_discrete_map={'cpc': '#54A24B', 'cpa': '#E45756'})
fig.update_traces(texttemplate='₹%{text:,.2f}', textposition='outside')
fig.update_layout(xaxis_title='Platform', yaxis_title='Cost', height=550)
fig.show()

# Spend vs Conversions efficiency
fig = px.scatter(summary, x='spend', y='conversions', size='clicks', color='platform',
    title='Spend vs Conversions Efficiency', hover_data={'ctr': ':.2%', 'cpa': ':.2f'})
fig.update_layout(xaxis_title='Spend (₹)', yaxis_title='Conversions', height=600)
fig.show()

# Marketing funnel
funnel_data = summary.melt(id_vars='platform', value_vars=['views', 'clicks', 'conversions'],
    var_name='funnel_stage', value_name='count')

fig = px.bar(funnel_data, x='platform', y='count', color='funnel_stage', barmode='group',
    text='count', title='Marketing Funnel by Platform',
    color_discrete_map={'views': '#636EFA', 'clicks': '#00CC96', 'conversions': '#AB63FA'})
fig.update_traces(texttemplate='%{text:,.0f}', textposition='outside')
fig.update_layout(yaxis_type='log', yaxis_title='Count (log scale)', height=600)
fig.show()

# ROAS by platform (if revenue data available)
if analysis_df['revenue'].notna().any() and analysis_df['revenue'].sum() > 0:
    fig = px.bar(summary.sort_values('roas', ascending=True), y='platform', x='roas', orientation='h',
        title='ROAS by Platform', text='roas', color='roas', color_continuous_scale='Viridis')
    fig.update_traces(texttemplate='%{text:.2f}x', textposition='outside')
    fig.update_layout(xaxis_title='ROAS', yaxis_title='', height=500)
    fig.show()


# ============================================================================
# 6. STATISTICAL TESTING
# ============================================================================

print('\n--- Statistical Significance Test ---')
stat_df = summary[['platform', 'clicks', 'conversions']].copy()
stat_df['non_conversions'] = (stat_df['clicks'] - stat_df['conversions']).clip(lower=0)
contingency = stat_df[['conversions', 'non_conversions']].round().astype(int).values

if contingency.shape[0] >= 2:
    chi2, p_value, dof, expected = chi2_contingency(contingency)
    print(f'Chi-square test p-value: {p_value:.6f}')
    print('Result: Significant difference found' if p_value < 0.05 else 'Result: No significant difference')
else:
    print('Insufficient platforms for statistical testing')


# ============================================================================
# 7. PLATFORM RANKING
# ============================================================================

def minmax_score(series, higher_is_better=True):
    """Normalize series to 0-1 scale."""
    s = series.fillna(series.median())
    if s.max() == s.min():
        return pd.Series(0.5, index=s.index)
    score = (s - s.min()) / (s.max() - s.min())
    return score if higher_is_better else 1 - score


ranking = summary.copy()
weights = {
    'conversions': 0.25,
    'conversion_rate': 0.15,
    'ctr': 0.10,
    'cpc': 0.10,
    'cpa': 0.20,
    'roas': 0.20
}
directions = {
    'conversions': True,
    'conversion_rate': True,
    'ctr': True,
    'cpc': False,
    'cpa': False,
    'roas': True
}

ranking['overall_score'] = 0
for metric, weight in weights.items():
    if metric in ranking.columns:
        ranking['overall_score'] += minmax_score(ranking[metric], directions[metric]) * weight

ranking = ranking.sort_values('overall_score', ascending=False)

print('\n--- Platform Ranking ---')
print(ranking[['platform', 'overall_score', 'conversions', 'cpa', 'roas']])
