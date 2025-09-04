"""
Utility Functions for Load and Weather Analysis
Common helper functions used across the application
"""

import pandas as pd
import numpy as np
import streamlit as st
from typing import List, Dict, Any, Optional, Tuple
import yaml
from datetime import datetime, timedelta
import base64
import io


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file"""
    try:
        with open(config_path, 'r') as file:
            return yaml.safe_load(file)
    except Exception as e:
        st.error(f"Error loading config: {str(e)}")
        return {}


def format_large_number(number: float, unit: str = "") -> str:
    """Format large numbers with appropriate suffixes"""
    if abs(number) >= 1e6:
        return f"{number/1e6:.1f}M {unit}"
    elif abs(number) >= 1e3:
        return f"{number/1e3:.1f}K {unit}"
    else:
        return f"{number:.1f} {unit}"


def calculate_percentage_change(current: float, previous: float) -> float:
    """Calculate percentage change between two values"""
    if previous == 0:
        return 0
    return ((current - previous) / previous) * 100


def get_season(month: int) -> str:
    """Get season from month number"""
    if month in [12, 1, 2]:
        return "Winter"
    elif month in [3, 4, 5]:
        return "Spring"
    elif month in [6, 7, 8]:
        return "Summer"
    else:
        return "Fall"


def detect_outliers(data: pd.Series, method: str = "iqr", threshold: float = 1.5) -> pd.Series:
    """
    Detect outliers in data series
    
    Args:
        data: pandas Series
        method: 'iqr' or 'zscore'
        threshold: threshold for outlier detection
        
    Returns:
        Boolean series indicating outliers
    """
    if method == "iqr":
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - threshold * IQR
        upper_bound = Q3 + threshold * IQR
        return (data < lower_bound) | (data > upper_bound)
    
    elif method == "zscore":
        z_scores = np.abs((data - data.mean()) / data.std())
        return z_scores > threshold
    
    else:
        raise ValueError("Method must be 'iqr' or 'zscore'")


def create_time_periods(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Split dataframe into different time periods
    
    Args:
        df: DataFrame with datetime index
        
    Returns:
        Dictionary with different time period dataframes
    """
    periods = {}
    
    # By hour of day
    periods['hourly'] = df.groupby(df.index.hour).agg({
        'load': ['mean', 'min', 'max', 'std'],
        'temperature': ['mean', 'min', 'max', 'std']
    }).round(2)
    
    # By day of week
    periods['daily'] = df.groupby(df.index.dayofweek).agg({
        'load': ['mean', 'min', 'max', 'std'],
        'temperature': ['mean', 'min', 'max', 'std']
    }).round(2)
    
    # By month
    periods['monthly'] = df.groupby(df.index.month).agg({
        'load': ['mean', 'min', 'max', 'std'],
        'temperature': ['mean', 'min', 'max', 'std']
    }).round(2)
    
    return periods


def calculate_load_metrics(load_series: pd.Series) -> Dict[str, float]:
    """
    Calculate standard load metrics
    
    Args:
        load_series: Series of load values
        
    Returns:
        Dictionary of load metrics
    """
    metrics = {
        'peak_load': load_series.max(),
        'min_load': load_series.min(),
        'avg_load': load_series.mean(),
        'load_factor': load_series.mean() / load_series.max(),
        'peak_to_valley_ratio': load_series.max() / load_series.min(),
        'coefficient_of_variation': load_series.std() / load_series.mean(),
        'percentile_95': load_series.quantile(0.95),
        'percentile_05': load_series.quantile(0.05)
    }
    
    return metrics


def get_peak_hours(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """
    Get top peak load hours
    
    Args:
        df: DataFrame with load data
        top_n: Number of top hours to return
        
    Returns:
        DataFrame with peak hours information
    """
    peak_hours = df.nlargest(top_n, 'load')[['load', 'temperature']]
    peak_hours['hour'] = peak_hours.index.hour
    peak_hours['day_of_week'] = peak_hours.index.day_name()
    peak_hours['month'] = peak_hours.index.month_name()
    peak_hours['date'] = peak_hours.index.date
    
    return peak_hours


def calculate_correlation_significance(x: pd.Series, y: pd.Series, alpha: float = 0.05) -> Dict[str, float]:
    """
    Calculate correlation and its statistical significance
    
    Args:
        x, y: Data series
        alpha: Significance level
        
    Returns:
        Dictionary with correlation statistics
    """
    from scipy.stats import pearsonr
    
    # Remove NaN values
    clean_data = pd.DataFrame({'x': x, 'y': y}).dropna()
    if len(clean_data) < 3:
        return {'correlation': 0, 'p_value': 1, 'significant': False}
    
    corr, p_value = pearsonr(clean_data['x'], clean_data['y'])
    
    return {
        'correlation': corr,
        'p_value': p_value,
        'significant': p_value < alpha,
        'sample_size': len(clean_data)
    }


def create_download_link(df: pd.DataFrame, filename: str, file_format: str = "csv") -> str:
    """
    Create download link for dataframe
    
    Args:
        df: DataFrame to download
        filename: Name for the file
        file_format: 'csv' or 'excel'
        
    Returns:
        Download link HTML
    """
    if file_format.lower() == "csv":
        csv = df.to_csv(index=True)
        b64 = base64.b64encode(csv.encode()).decode()
        href = f'<a href="data:file/csv;base64,{b64}" download="{filename}.csv">Download {filename}.csv</a>'
    
    elif file_format.lower() == "excel":
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df.to_excel(writer, index=True, sheet_name='Data')
        excel_data = output.getvalue()
        b64 = base64.b64encode(excel_data).decode()
        href = f'<a href="data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,{b64}" download="{filename}.xlsx">Download {filename}.xlsx</a>'
    
    else:
        return "Unsupported format"
    
    return href


def validate_uploaded_file(uploaded_file, expected_columns: List[str]) -> Tuple[bool, str]:
    """
    Validate uploaded file structure
    
    Args:
        uploaded_file: Streamlit uploaded file
        expected_columns: List of expected column names
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    try:
        if uploaded_file.type == "text/csv":
            df = pd.read_csv(uploaded_file)
        elif uploaded_file.type in ["application/vnd.ms-excel", 
                                   "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"]:
            df = pd.read_excel(uploaded_file)
        else:
            return False, "Unsupported file format. Please upload CSV or Excel files."
        
        # Check for required columns
        missing_cols = [col for col in expected_columns if col not in df.columns]
        if missing_cols:
            return False, f"Missing required columns: {', '.join(missing_cols)}"
        
        # Check if file has data
        if len(df) == 0:
            return False, "File is empty"
        
        return True, "File validation successful"
        
    except Exception as e:
        return False, f"Error reading file: {str(e)}"


def format_datetime_for_display(dt: datetime) -> str:
    """Format datetime for display in UI"""
    return dt.strftime("%Y-%m-%d %H:%M")


def get_color_palette(n_colors: int) -> List[str]:
    """Get a color palette for visualizations"""
    # Professional color palette
    colors = [
        '#1f77b4',  # Blue
        '#ff7f0e',  # Orange
        '#2ca02c',  # Green
        '#d62728',  # Red
        '#9467bd',  # Purple
        '#8c564b',  # Brown
        '#e377c2',  # Pink
        '#7f7f7f',  # Gray
        '#bcbd22',  # Olive
        '#17becf'   # Cyan
    ]
    
    # Repeat colors if needed
    return (colors * (n_colors // len(colors) + 1))[:n_colors]


def calculate_energy_consumption(load_series: pd.Series, time_interval_hours: float = 1.0) -> float:
    """
    Calculate total energy consumption from load series
    
    Args:
        load_series: Series of load values (MW)
        time_interval_hours: Time interval between readings in hours
        
    Returns:
        Total energy consumption in MWh
    """
    return load_series.sum() * time_interval_hours


def identify_load_patterns(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Identify common load patterns
    
    Args:
        df: DataFrame with load and time features
        
    Returns:
        Dictionary with pattern analysis
    """
    patterns = {}
    
    # Weekend vs weekday patterns
    weekday_load = df[df['day_of_week'] < 5]['load'].mean()
    weekend_load = df[df['day_of_week'] >= 5]['load'].mean()
    
    patterns['weekend_vs_weekday'] = {
        'weekday_avg': weekday_load,
        'weekend_avg': weekend_load,
        'weekend_ratio': weekend_load / weekday_load if weekday_load > 0 else 1
    }
    
    # Peak hours identification
    hourly_avg = df.groupby('hour')['load'].mean()
    peak_hours = hourly_avg.nlargest(3).index.tolist()
    off_peak_hours = hourly_avg.nsmallest(3).index.tolist()
    
    patterns['peak_hours'] = {
        'peak_hours': peak_hours,
        'off_peak_hours': off_peak_hours,
        'peak_load': hourly_avg[peak_hours].mean(),
        'off_peak_load': hourly_avg[off_peak_hours].mean()
    }
    
    # Seasonal patterns
    if 'season' in df.columns:
        seasonal_avg = df.groupby('season')['load'].mean()
        patterns['seasonal'] = seasonal_avg.to_dict()
    
    return patterns


@st.cache_data
def cached_calculation(func, *args, **kwargs):
    """Generic caching wrapper for expensive calculations"""
    return func(*args, **kwargs)


def display_metric_card(title: str, value: str, delta: Optional[str] = None, 
                       help_text: Optional[str] = None):
    """Display a metric card in Streamlit"""
    col1, col2 = st.columns([3, 1])
    with col1:
        st.metric(
            label=title,
            value=value,
            delta=delta,
            help=help_text
        )


def create_summary_table(data: Dict[str, Any], title: str = "Summary Statistics") -> pd.DataFrame:
    """
    Create a formatted summary table from dictionary data
    
    Args:
        data: Dictionary with summary statistics
        title: Table title
        
    Returns:
        Formatted DataFrame for display
    """
    summary_list = []
    
    def flatten_dict(d, parent_key='', sep='_'):
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(flatten_dict(v, new_key, sep=sep).items())
            else:
                items.append((new_key, v))
        return dict(items)
    
    flat_data = flatten_dict(data)
    
    for key, value in flat_data.items():
        if isinstance(value, (int, float)):
            if abs(value) >= 1000:
                formatted_value = format_large_number(value)
            else:
                formatted_value = f"{value:.2f}" if isinstance(value, float) else str(value)
        else:
            formatted_value = str(value)
        
        summary_list.append({
            'Metric': key.replace('_', ' ').title(),
            'Value': formatted_value
        })
    
    return pd.DataFrame(summary_list)