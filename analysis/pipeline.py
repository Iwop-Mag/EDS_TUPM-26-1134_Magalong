import os
import json
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend safe for Flask threads
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go


class PipelineError(Exception):
    """Custom exception for expected data pipeline validation errors."""
    pass


def load_datasets(gen_path: str, weather_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stage 1: Load raw generation and weather CSVs and verify required columns."""
    if not os.path.exists(gen_path):
        raise PipelineError(f"Generation dataset not found at: {gen_path}")
    if not os.path.exists(weather_path):
        raise PipelineError(f"Weather sensor dataset not found at: {weather_path}")

    try:
        df_gen = pd.read_csv(gen_path)
        df_weather = pd.read_csv(weather_path)
    except Exception as exc:
        raise PipelineError(f"Failed to parse CSV files: {exc}")

    req_gen_cols = {'DATE_TIME', 'SOURCE_KEY', 'DC_POWER', 'AC_POWER', 'DAILY_YIELD'}
    req_weather_cols = {'DATE_TIME', 'AMBIENT_TEMPERATURE', 'MODULE_TEMPERATURE', 'IRRADIATION'}

    missing_gen = req_gen_cols - set(df_gen.columns)
    missing_weather = req_weather_cols - set(df_weather.columns)
    if missing_gen:
        raise PipelineError(f"Generation CSV missing required columns: {sorted(missing_gen)}")
    if missing_weather:
        raise PipelineError(f"Weather CSV missing required columns: {sorted(missing_weather)}")

    return df_gen, df_weather


def standardize_and_merge(df_gen: pd.DataFrame, df_weather: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Stage 2: Standardize timestamps/numeric units, align telemetry, and log conversion issues."""
    gen = df_gen.copy()
    weather = df_weather.copy()

    # Parse timestamps (Plant 1 generation uses DD-MM-YYYY HH:MM; weather uses YYYY-MM-DD HH:MM:SS)
    gen['DATE_TIME'] = pd.to_datetime(gen['DATE_TIME'], dayfirst=True, errors='coerce')
    weather['DATE_TIME'] = pd.to_datetime(weather['DATE_TIME'], errors='coerce')

    gen_bad_ts = int(gen['DATE_TIME'].isna().sum())
    weather_bad_ts = int(weather['DATE_TIME'].isna().sum())

    gen = gen.dropna(subset=['DATE_TIME'])
    weather = weather.dropna(subset=['DATE_TIME'])

    # Convert numeric columns and track conversion failures
    num_gen_cols = ['DC_POWER', 'AC_POWER', 'DAILY_YIELD']
    num_weather_cols = ['AMBIENT_TEMPERATURE', 'MODULE_TEMPERATURE', 'IRRADIATION']

    conv_failures = 0
    for col in num_gen_cols:
        before_na = gen[col].isna().sum()
        gen[col] = pd.to_numeric(gen[col], errors='coerce')
        conv_failures += int(gen[col].isna().sum() - before_na)

    for col in num_weather_cols:
        before_na = weather[col].isna().sum()
        weather[col] = pd.to_numeric(weather[col], errors='coerce')
        conv_failures += int(weather[col].isna().sum() - before_na)

    # Note: In Plant 1 Generation Data, DC_POWER is reported in ~10x scale relative to AC_POWER (W vs kW)
    # Normalize DC_POWER to kW to match AC_POWER (kW)
    gen['DC_POWER_KW'] = gen['DC_POWER'] / 10.0

    # Inner-join synchronized 15-minute telemetry records
    merged = pd.merge(
        gen[['DATE_TIME', 'SOURCE_KEY', 'DC_POWER_KW', 'AC_POWER', 'DAILY_YIELD']],
        weather[['DATE_TIME', 'AMBIENT_TEMPERATURE', 'MODULE_TEMPERATURE', 'IRRADIATION']],
        on='DATE_TIME',
        how='inner'
    )

    # Derived thermal differential (Module Temp - Ambient Temp in deg C) as cloud-heating proxy
    merged['THERMAL_DELTA_C'] = merged['MODULE_TEMPERATURE'] - merged['AMBIENT_TEMPERATURE']

    meta = {
        'raw_gen_rows': int(len(df_gen)),
        'raw_weather_rows': int(len(df_weather)),
        'timestamp_parse_failures': gen_bad_ts + weather_bad_ts,
        'numeric_conversion_failures': conv_failures,
        'merged_rows': int(len(merged))
    }
    return merged, meta


def apply_unique_filter(
    df: pd.DataFrame,
    inverter_id: str = '1BY6WEcLGh8j5v7',
    start_date: str = '2020-05-15',
    end_date: str = '2020-05-28'
) -> tuple[pd.DataFrame, dict]:
    """Stage 3: Apply approved unique subset filter (specific inverter, 14-day window, active daylight 06:00-18:00)."""
    subset = df[df['SOURCE_KEY'] == inverter_id].copy()
    after_inv = len(subset)

    mask_date = (subset['DATE_TIME'] >= pd.Timestamp(start_date)) & (
        subset['DATE_TIME'] < pd.Timestamp(end_date) + pd.Timedelta(days=1)
    )
    subset = subset[mask_date].copy()
    after_date = len(subset)

    # Restrict to active solar generation window (06:00 to 18:00) to exclude night-time zero-irradiance noise
    subset['HOUR'] = subset['DATE_TIME'].dt.hour
    subset = subset[(subset['HOUR'] >= 6) & (subset['HOUR'] <= 18)].copy()
    after_daylight = len(subset)

    if subset.empty:
        raise PipelineError(
            f"Unique filter returned 0 rows for Inverter '{inverter_id}' between {start_date} and {end_date}."
        )

    filter_log = {
        'inverter_id': inverter_id,
        'date_range': f"{start_date} to {end_date}",
        'daylight_window': '06:00 to 18:00',
        'rows_after_inverter': int(after_inv),
        'rows_after_date_range': int(after_date),
        'rows_after_daylight_filter': int(after_daylight)
    }
    return subset, filter_log


def clean_and_flag_outliers(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Stage 4: Handle missing values, remove duplicates, define comparison groups, and flag IQR outliers."""
    cleaned = df.copy()
    initial_rows = len(cleaned)

    # 1. Remove exact duplicate timestamp+inverter rows
    dup_count = int(cleaned.duplicated(subset=['DATE_TIME', 'SOURCE_KEY']).sum())
    cleaned = cleaned.drop_duplicates(subset=['DATE_TIME', 'SOURCE_KEY'])

    # 2. Drop rows missing critical analytical measurements (AC_POWER, IRRADIATION, MODULE_TEMPERATURE)
    critical_cols = ['AC_POWER', 'IRRADIATION', 'MODULE_TEMPERATURE', 'AMBIENT_TEMPERATURE']
    missing_count = int(cleaned[critical_cols].isna().any(axis=1).sum())
    cleaned = cleaned.dropna(subset=critical_cols)

    # 3. Remove physically invalid negative readings
    invalid_neg = int(((cleaned['AC_POWER'] < 0) | (cleaned['IRRADIATION'] < 0)).sum())
    cleaned = cleaned[(cleaned['AC_POWER'] >= 0) & (cleaned['IRRADIATION'] >= 0)].copy()

    if len(cleaned) < 10:
        raise PipelineError("Insufficient valid observations (< 10 rows) remaining after data cleaning.")

    # 4. Define justified REN-03 comparison groups based on measured irradiance threshold (0.50 kW/m^2)
    # Clear-Sky / High-Irradiance (>= 0.50 kW/m^2) vs. Cloud-Attenuated / Low-Irradiance (< 0.50 kW/m^2)
    cleaned['SKY_REGIME'] = np.where(
        cleaned['IRRADIATION'] >= 0.50,
        'Clear-Sky (>= 0.50 kW/m2)',
        'Cloud-Attenuated (< 0.50 kW/m2)'
    )
    cleaned['DATE_STR'] = cleaned['DATE_TIME'].dt.strftime('%Y-%m-%d')

    # 5. Flag outliers using the 1.5 * IQR rule (retained in dataset as valid meteorological events, documented)
    outlier_summary = {}
    for col in ['AC_POWER', 'IRRADIATION', 'THERMAL_DELTA_C']:
        vals = cleaned[col].to_numpy(dtype=float)
        q1 = float(np.percentile(vals, 25))
        q3 = float(np.percentile(vals, 75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        flag_col = f"{col}_OUTLIER"
        cleaned[flag_col] = (vals < lower) | (vals > upper)
        outlier_summary[col] = {
            'q1': round(q1, 4),
            'q3': round(q3, 4),
            'iqr': round(iqr, 4),
            'lower_bound': round(lower, 4),
            'upper_bound': round(upper, 4),
            'flagged_count': int(cleaned[flag_col].sum())
        }

    clean_log = {
        'rows_before_cleaning': int(initial_rows),
        'duplicates_removed': dup_count,
        'missing_rows_removed': missing_count,
        'invalid_negative_removed': invalid_neg,
        'final_clean_rows': int(len(cleaned)),
        'outliers': outlier_summary
    }
    return cleaned, clean_log


def _numpy_variable_stats(arr: np.ndarray, unit: str) -> dict:
    """Compute sample statistics strictly via NumPy (ddof=1 for sample std/var)."""
    n = int(arr.size)
    if n < 2:
        raise PipelineError("At least 2 observations are required to compute sample variance and skewness.")

    mean_val = float(np.mean(arr))
    median_val = float(np.median(arr))
    std_val = float(np.std(arr, ddof=1))
    var_val = float(np.var(arr, ddof=1))
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    q1 = float(np.percentile(arr, 25))
    q3 = float(np.percentile(arr, 75))
    iqr_val = q3 - q1

    # Adjusted Fisher-Pearson sample skewness G1 using NumPy moments
    if std_val > 0 and n >= 3:
        m3 = float(np.mean((arr - mean_val) ** 3))
        s3 = float(np.mean((arr - mean_val) ** 2) ** 1.5)
        g1 = m3 / s3
        skew_val = float((np.sqrt(n * (n - 1)) / (n - 2)) * g1)
    else:
        skew_val = 0.0

    return {
        'count': n,
        'unit': unit,
        'mean': round(mean_val, 4),
        'median': round(median_val, 4),
        'std_sample': round(std_val, 4),
        'var_sample': round(var_val, 4),
        'skewness_g1': round(skew_val, 4),
        'min': round(min_val, 4),
        'max': round(max_val, 4),
        'range': round(max_val - min_val, 4),
        'iqr': round(iqr_val, 4)
    }


def compute_analytics(df: pd.DataFrame) -> dict:
    """Stage 5: Compute descriptive stats, distribution metrics, correlations, and group comparisons."""
    ac_power = df['AC_POWER'].to_numpy(dtype=float)
    irrad = df['IRRADIATION'].to_numpy(dtype=float)
    thermal_delta = df['THERMAL_DELTA_C'].to_numpy(dtype=float)

    stats_ac = _numpy_variable_stats(ac_power, 'kW')
    stats_irr = _numpy_variable_stats(irrad, 'kW/m2')
    stats_td = _numpy_variable_stats(thermal_delta, 'deg C')

    # Pearson correlation checks (guard against zero variance)
    if np.std(ac_power, ddof=1) == 0 or np.std(irrad, ddof=1) == 0:
        r_power_irr = None
    else:
        r_power_irr = round(float(np.corrcoef(ac_power, irrad)[0, 1]), 4)

    if np.std(ac_power, ddof=1) == 0 or np.std(thermal_delta, ddof=1) == 0:
        r_power_td = None
    else:
        r_power_td = round(float(np.corrcoef(ac_power, thermal_delta)[0, 1]), 4)

    # Group comparison across Sky Regimes
    groups = {}
    for regime_name, grp_df in df.groupby('SKY_REGIME'):
        g_ac = grp_df['AC_POWER'].to_numpy(dtype=float)
        g_irr = grp_df['IRRADIATION'].to_numpy(dtype=float)
        g_td = grp_df['THERMAL_DELTA_C'].to_numpy(dtype=float)
        groups[regime_name] = {
            'n': int(len(grp_df)),
            'ac_power_mean_kw': round(float(np.mean(g_ac)), 4),
            'ac_power_median_kw': round(float(np.median(g_ac)), 4),
            'ac_power_std_kw': round(float(np.std(g_ac, ddof=1)), 4) if len(g_ac) > 1 else 0.0,
            'irradiance_mean_kwm2': round(float(np.mean(g_irr)), 4),
            'thermal_delta_mean_c': round(float(np.mean(g_td)), 4)
        }

    return {
        'ddof_convention': 'Sample statistics (ddof=1)',
        'skewness_definition': 'Adjusted Fisher-Pearson standardized moment coefficient (G1)',
        'variables': {
            'AC_POWER': stats_ac,
            'IRRADIATION': stats_irr,
            'THERMAL_DELTA_C': stats_td
        },
        'correlations': {
            'AC_POWER_vs_IRRADIATION_pearson_r': r_power_irr,
            'AC_POWER_vs_THERMAL_DELTA_pearson_r': r_power_td
        },
        'group_comparison': groups
    }


def generate_visualizations(df: pd.DataFrame, static_dir: str, anim_dir: str) -> dict:
    """Stage 6: Generate 3 distinct static PNG plots and 2 playable Plotly HTML animations."""
    os.makedirs(static_dir, exist_ok=True)
    os.makedirs(anim_dir, exist_ok=True)

    plt.style.use('seaborn-v0_8-whitegrid')
    colors = {
        'Clear-Sky (>= 0.50 kW/m2)': '#E67E22',
        'Cloud-Attenuated (< 0.50 kW/m2)': '#2980B9'
    }

    # --- Static Graph 1: Scatter Plot (AC Power vs. Irradiance by Sky Regime) ---
    fig1, ax1 = plt.subplots(figsize=(8, 5), dpi=150)
    for regime, grp in df.groupby('SKY_REGIME'):
        ax1.scatter(
            grp['IRRADIATION'], grp['AC_POWER'],
            label=f"{regime} (n={len(grp)})",
            color=colors.get(regime, '#34495E'),
            alpha=0.72, edgecolors='none', s=32
        )
    ax1.axvline(0.50, color='#7F8C8D', linestyle='--', linewidth=1.2, label='Cloud Proxy Threshold (0.50 kW/m²)')
    ax1.set_title('AC Power Output vs. Solar Irradiance by Sky Regime (Inverter 1BY6WEcLGh8j5v7)', fontsize=11, fontweight='bold')
    ax1.set_xlabel('Solar Irradiance (kW/m²)', fontsize=10)
    ax1.set_ylabel('AC Power Output (kW)', fontsize=10)
    ax1.legend(frameon=True, fontsize=8.5)
    fig1.tight_layout()
    s1_path = os.path.join(static_dir, 'static_1_scatter.png')
    fig1.savefig(s1_path)
    plt.close(fig1)

    # --- Static Graph 2: Boxplot (AC Power Distribution Across Comparison Groups) ---
    fig2, ax2 = plt.subplots(figsize=(8, 5), dpi=150)
    regimes_order = ['Cloud-Attenuated (< 0.50 kW/m2)', 'Clear-Sky (>= 0.50 kW/m2)']
    box_data = [df[df['SKY_REGIME'] == r]['AC_POWER'].to_numpy() for r in regimes_order if r in df['SKY_REGIME'].values]
    box_labels = [r for r in regimes_order if r in df['SKY_REGIME'].values]

    bp = ax2.boxplot(box_data, tick_labels=box_labels, patch_artist=True, widths=0.45)
    for patch, label in zip(bp['boxes'], box_labels):
        patch.set_facecolor(colors.get(label, '#95A5A6'))
        patch.set_alpha(0.75)
    ax2.set_title('AC Power Distribution: Cloud-Attenuated vs. Clear-Sky Regimes', fontsize=11, fontweight='bold')
    ax2.set_ylabel('AC Power Output (kW)', fontsize=10)
    fig2.tight_layout()
    s2_path = os.path.join(static_dir, 'static_2_boxplot.png')
    fig2.savefig(s2_path)
    plt.close(fig2)

    # --- Static Graph 3: Histogram (Irradiance Distribution & Cloud Threshold) ---
    fig3, ax3 = plt.subplots(figsize=(8, 5), dpi=150)
    ax3.hist(df['IRRADIATION'], bins=24, color='#F39C12', edgecolor='#2C3E50', alpha=0.82)
    ax3.axvline(0.50, color='#C0392B', linestyle='--', linewidth=1.6, label='Cloud-Attenuation Cutoff (0.50 kW/m²)')
    ax3.set_title('Daylight Solar Irradiance Distribution (06:00–18:00, May 15–28, 2020)', fontsize=11, fontweight='bold')
    ax3.set_xlabel('Solar Irradiance (kW/m²)', fontsize=10)
    ax3.set_ylabel('Observation Frequency (15-min intervals)', fontsize=10)
    ax3.legend(frameon=True, fontsize=9)
    fig3.tight_layout()
    s3_path = os.path.join(static_dir, 'static_3_histogram.png')
    fig3.savefig(s3_path)
    plt.close(fig3)

    # --- Animation 1: Playable Diurnal AC Power Profile Across Dates (Plotly) ---
    df_anim1 = df.sort_values('DATE_TIME').copy()
    df_anim1['TIME_OF_DAY'] = df_anim1['DATE_TIME'].dt.strftime('%H:%M')
    max_power = float(df_anim1['AC_POWER'].max()) * 1.1

    fig_anim1 = px.line(
        df_anim1,
        x='TIME_OF_DAY',
        y='AC_POWER',
        animation_frame='DATE_STR',
        markers=True,
        title='Animation 1: Diurnal AC Power Generation Profile by Date (kW)',
        labels={'TIME_OF_DAY': 'Time of Day (HH:MM)', 'AC_POWER': 'AC Power (kW)', 'DATE_STR': 'Date'},
        range_y=[0, max_power]
    )
    fig_anim1.update_traces(line_color='#E67E22', marker=dict(size=6))
    fig_anim1.update_layout(
        template='plotly_white',
        height=440,
        margin=dict(l=40, r=20, t=55, b=40),
        xaxis=dict(tickangle=-45, nticks=13)
    )
    a1_path = os.path.join(anim_dir, 'anim_1_daily_profile.html')
    fig_anim1.write_html(a1_path, include_plotlyjs='cdn', full_html=True)

    # --- Animation 2: Cumulative Observation Reveal of Power vs. Irradiance Across Dates ---
    dates_sorted = sorted(df_anim1['DATE_STR'].unique())
    frames = []
    max_irr = float(df_anim1['IRRADIATION'].max()) * 1.08

    for d in dates_sorted:
        cum_df = df_anim1[df_anim1['DATE_STR'] <= d]
        frames.append(
            go.Frame(
                data=[
                    go.Scatter(
                        x=cum_df['IRRADIATION'],
                        y=cum_df['AC_POWER'],
                        mode='markers',
                        marker=dict(
                            size=7,
                            color=cum_df['THERMAL_DELTA_C'],
                            colorscale='Viridis',
                            cmin=float(df_anim1['THERMAL_DELTA_C'].min()),
                            cmax=float(df_anim1['THERMAL_DELTA_C'].max()),
                            colorbar=dict(title='ΔT (°C)'),
                            opacity=0.8
                        ),
                        text=cum_df['DATE_TIME'].dt.strftime('%Y-%m-%d %H:%M')
                    )
                ],
                name=d
            )
        )

    init_df = df_anim1[df_anim1['DATE_STR'] <= dates_sorted[0]]
    fig_anim2 = go.Figure(
        data=[
            go.Scatter(
                x=init_df['IRRADIATION'],
                y=init_df['AC_POWER'],
                mode='markers',
                marker=dict(
                    size=7,
                    color=init_df['THERMAL_DELTA_C'],
                    colorscale='Viridis',
                    cmin=float(df_anim1['THERMAL_DELTA_C'].min()),
                    cmax=float(df_anim1['THERMAL_DELTA_C'].max()),
                    colorbar=dict(title='ΔT (°C)'),
                    opacity=0.8
                ),
                text=init_df['DATE_TIME'].dt.strftime('%Y-%m-%d %H:%M')
            )
        ],
        layout=go.Layout(
            title='Animation 2: Cumulative Power–Irradiance Response & Thermal Differential (ΔT)',
            xaxis=dict(title='Solar Irradiance (kW/m²)', range=[0, max_irr]),
            yaxis=dict(title='AC Power Output (kW)', range=[0, max_power]),
            template='plotly_white',
            height=450,
            margin=dict(l=40, r=20, t=55, b=40),
            updatemenus=[
                dict(
                    type='buttons',
                    showactive=False,
                    y=1.14,
                    x=0.0,
                    xanchor='left',
                    buttons=[
                        dict(
                            label='▶ Play',
                            method='animate',
                            args=[None, {'frame': {'duration': 550, 'redraw': True}, 'fromcurrent': True}]
                        ),
                        dict(
                            label='⏸ Pause',
                            method='animate',
                            args=[[None], {'frame': {'duration': 0, 'redraw': False}, 'mode': 'immediate'}]
                        )
                    ]
                )
            ],
            sliders=[
                dict(
                    active=0,
                    steps=[
                        dict(
                            method='animate',
                            args=[[f.name], {'frame': {'duration': 300, 'redraw': True}, 'mode': 'immediate'}],
                            label=f.name
                        )
                        for f in frames
                    ],
                    x=0.18,
                    len=0.82,
                    y=1.14
                )
            ]
        ),
        frames=frames
    )
    a2_path = os.path.join(anim_dir, 'anim_2_cumulative_scatter.html')
    fig_anim2.write_html(a2_path, include_plotlyjs='cdn', full_html=True)

    return {
        'static_1': 'static_1_scatter.png',
        'static_2': 'static_2_boxplot.png',
        'static_3': 'static_3_histogram.png',
        'anim_1': 'anim_1_daily_profile.html',
        'anim_2': 'anim_2_cumulative_scatter.html'
    }


def run_pipeline(base_dir: str) -> dict:
    """Execute the end-to-end REN-03 pipeline, export tables/plots, and return summary JSON."""
    t0 = time.perf_counter()

    gen_path = os.path.join(base_dir, 'data', 'Plant_1_Generation_Data.csv')
    weather_path = os.path.join(base_dir, 'data', 'Plant_1_Weather_Sensor_Data.csv')
    cleaned_csv_path = os.path.join(base_dir, 'data', 'cleaned_ren03_subset.csv')
    static_dir = os.path.join(base_dir, 'outputs', 'static')
    anim_dir = os.path.join(base_dir, 'outputs', 'animations')
    tables_dir = os.path.join(base_dir, 'outputs', 'tables')
    os.makedirs(tables_dir, exist_ok=True)

    df_gen, df_weather = load_datasets(gen_path, weather_path)
    merged_df, merge_meta = standardize_and_merge(df_gen, df_weather)
    filtered_df, filter_log = apply_unique_filter(merged_df)
    cleaned_df, clean_log = clean_and_flag_outliers(filtered_df)
    analytics = compute_analytics(cleaned_df)
    viz_files = generate_visualizations(cleaned_df, static_dir, anim_dir)

    # Export cleaned dataset and summary JSON/CSV tables
    cleaned_df.to_csv(cleaned_csv_path, index=False)

    stats_rows = []
    for var_name, v_dict in analytics['variables'].items():
        row = {'variable': var_name}
        row.update(v_dict)
        stats_rows.append(row)
    pd.DataFrame(stats_rows).to_csv(os.path.join(tables_dir, 'descriptive_statistics.csv'), index=False)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    summary = {
        'topic_id': 'REN-03',
        'project_title': 'Cloud Cover Interference & Irradiance Attenuation Analysis in Grid-Tied Solar PV Telemetry',
        'dataset_source': 'Kaggle Solar Power Generation Data (Plant 1 Generation & Weather Sensor Telemetry)',
        'execution_time_ms': elapsed_ms,
        'merge_meta': merge_meta,
        'filter_log': filter_log,
        'clean_log': clean_log,
        'analytics': analytics,
        'visualizations': viz_files,
        'preview_rows': cleaned_df[
            ['DATE_TIME', 'SOURCE_KEY', 'IRRADIATION', 'AC_POWER', 'AMBIENT_TEMPERATURE', 'MODULE_TEMPERATURE', 'THERMAL_DELTA_C', 'SKY_REGIME']
        ].head(12).assign(DATE_TIME=lambda d: d['DATE_TIME'].dt.strftime('%Y-%m-%d %H:%M')).to_dict(orient='records')
    }

    summary_json_path = os.path.join(tables_dir, 'analysis_summary.json')
    with open(summary_json_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == '__main__':
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    res = run_pipeline(root)
    print(f"Pipeline completed in {res['execution_time_ms']} ms | Clean rows: {res['clean_log']['final_clean_rows']}")