"""
Data Processing Module for Load and Weather Analysis
Handles data loading, validation, cleaning, and feature engineering
"""

import pandas as pd
import numpy as np
import yaml
from datetime import datetime, timedelta
from typing import Tuple, Dict, Any, Optional
import streamlit as st
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


class DataProcessor:
    """
    Comprehensive data processing class for load and weather data
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize with configuration"""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.load_data = None
        self.weather_data = None
        self.processed_data = None
        
    def load_hourly_data(self, file_path: str, data_type: str) -> pd.DataFrame:
        """
        Load hourly data from the specific format (h1, h2, ..., h24)
        
        Args:
            file_path: Path to data file
            data_type: 'load' or 'weather'
            
        Returns:
            DataFrame with datetime index and hourly values
        """
        try:
            # Read the data
            df = pd.read_csv(file_path)
            
            # Validate columns
            expected_cols = ['zone_id' if data_type == 'load' else 'station_id', 
                           'year', 'month', 'day'] + [f'h{i}' for i in range(1, 25)]
            
            if not all(col in df.columns for col in expected_cols[:4]):
                raise ValueError(f"Missing required columns for {data_type} data")
            
            # Convert to long format
            processed_rows = []
            
            for _, row in df.iterrows():
                for hour in range(1, 25):
                    hour_col = f'h{hour}'
                    if hour_col in df.columns:
                        # Create datetime
                        dt = datetime(
                            year=int(row['year']),
                            month=int(row['month']),
                            day=int(row['day']),
                            hour=hour-1  # Convert to 0-23 format
                        )
                        
                        value = row[hour_col]
                        if pd.notna(value):
                            processed_rows.append({
                                'datetime': dt,
                                'value': float(value),
                                'zone_id' if data_type == 'load' else 'station_id': 
                                    row['zone_id' if data_type == 'load' else 'station_id']
                            })
            
            # Create DataFrame
            result_df = pd.DataFrame(processed_rows)
            result_df.set_index('datetime', inplace=True)
            result_df.sort_index(inplace=True)
            
            return result_df
            
        except Exception as e:
            st.error(f"Error loading {data_type} data: {str(e)}")
            return pd.DataFrame()
    
    def validate_data(self, df: pd.DataFrame, data_type: str) -> Dict[str, Any]:
        """
        Validate data quality and return validation report
        
        Args:
            df: DataFrame to validate
            data_type: 'load' or 'weather'
            
        Returns:
            Dictionary with validation results
        """
        validation_report = {
            'data_type': data_type,
            'total_records': len(df),
            'date_range': (df.index.min(), df.index.max()) if len(df) > 0 else (None, None),
            'missing_values': df['value'].isna().sum(),
            'missing_percentage': (df['value'].isna().sum() / len(df) * 100) if len(df) > 0 else 0,
            'duplicates': df.index.duplicated().sum(),
            'outliers': 0,
            'data_quality': 'Good'
        }
        
        if len(df) == 0:
            validation_report['data_quality'] = 'No Data'
            return validation_report
        
        # Check reasonable ranges
        if data_type == 'load':
            min_val, max_val = self.config['data']['reasonable_load_range']
        else:
            min_val, max_val = self.config['data']['reasonable_temp_range']
        
        outliers = ((df['value'] < min_val) | (df['value'] > max_val)).sum()
        validation_report['outliers'] = outliers
        
        # Determine data quality
        if validation_report['missing_percentage'] > self.config['data']['max_missing_percentage']:
            validation_report['data_quality'] = 'Poor - Too many missing values'
        elif outliers > len(df) * 0.05:  # More than 5% outliers
            validation_report['data_quality'] = 'Fair - Many outliers detected'
        elif validation_report['duplicates'] > 0:
            validation_report['data_quality'] = 'Fair - Duplicate timestamps'
        
        return validation_report
    
    def clean_data(self, df: pd.DataFrame, data_type: str) -> pd.DataFrame:
        """
        Clean data by handling missing values and outliers
        
        Args:
            df: DataFrame to clean
            data_type: 'load' or 'weather'
            
        Returns:
            Cleaned DataFrame
        """
        df_clean = df.copy()
        
        # Remove duplicates
        df_clean = df_clean[~df_clean.index.duplicated(keep='first')]
        
        # Handle outliers
        if data_type == 'load':
            min_val, max_val = self.config['data']['reasonable_load_range']
        else:
            min_val, max_val = self.config['data']['reasonable_temp_range']
        
        # Cap extreme outliers
        df_clean.loc[df_clean['value'] < min_val, 'value'] = np.nan
        df_clean.loc[df_clean['value'] > max_val, 'value'] = np.nan
        
        # Handle missing values
        method = self.config['data']['interpolation_method']
        if method == 'linear':
            df_clean['value'] = df_clean['value'].interpolate(method='linear')
        elif method == 'forward_fill':
            df_clean['value'] = df_clean['value'].fillna(method='ffill')
        
        # Drop remaining NaNs
        df_clean = df_clean.dropna()
        
        return df_clean
    
    def create_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create time-based features
        
        Args:
            df: DataFrame with datetime index
            
        Returns:
            DataFrame with additional time features
        """
        df_features = df.copy()
        
        # Ensure datetime index
        if not isinstance(df_features.index, pd.DatetimeIndex):
            st.error("DataFrame must have datetime index for time features")
            return df_features
        
        # Basic time features
        df_features['hour'] = df_features.index.hour
        df_features['day_of_week'] = df_features.index.dayofweek
        df_features['day_of_year'] = df_features.index.dayofyear
        df_features['month'] = df_features.index.month
        df_features['quarter'] = df_features.index.quarter
        df_features['year'] = df_features.index.year
        
        # Cyclical features
        df_features['hour_sin'] = np.sin(2 * np.pi * df_features['hour'] / 24)
        df_features['hour_cos'] = np.cos(2 * np.pi * df_features['hour'] / 24)
        df_features['day_sin'] = np.sin(2 * np.pi * df_features['day_of_year'] / 365)
        df_features['day_cos'] = np.cos(2 * np.pi * df_features['day_of_year'] / 365)
        
        # Weekend indicator
        df_features['is_weekend'] = (df_features['day_of_week'] >= 5).astype(int)
        
        # Season
        df_features['season'] = pd.cut(df_features['month'], 
                                     bins=[0, 3, 6, 9, 12], 
                                     labels=['Winter', 'Spring', 'Summer', 'Fall'])
        
        return df_features
    
    def create_weather_derivatives(self, weather_df: pd.DataFrame) -> pd.DataFrame:
        """
        Create weather derivative features
        
        Args:
            weather_df: Weather DataFrame with temperature
            
        Returns:
            DataFrame with weather derivatives
        """
        df_weather = weather_df.copy()
        base_temp = self.config['analysis']['degree_day_base']
        
        # Heating and Cooling Degree Days
        df_weather['heating_dd'] = np.maximum(base_temp - df_weather['value'], 0)
        df_weather['cooling_dd'] = np.maximum(df_weather['value'] - base_temp, 0)
        
        # Temperature categories
        df_weather['temp_category'] = pd.cut(
            df_weather['value'],
            bins=[-float('inf'), 32, 50, 70, 85, float('inf')],
            labels=['Very Cold', 'Cold', 'Mild', 'Warm', 'Hot']
        )
        
        # Rolling statistics
        df_weather['temp_ma_24h'] = df_weather['value'].rolling(window=24, center=True).mean()
        df_weather['temp_std_24h'] = df_weather['value'].rolling(window=24, center=True).std()
        
        return df_weather
    
    def merge_load_weather(self, load_df: pd.DataFrame, weather_df: pd.DataFrame) -> pd.DataFrame:
        """
        Merge load and weather data on datetime
        
        Args:
            load_df: Load DataFrame
            weather_df: Weather DataFrame
            
        Returns:
            Merged DataFrame
        """
        # Rename value columns for clarity
        load_clean = load_df.copy()
        weather_clean = weather_df.copy()
        
        load_clean = load_clean.rename(columns={'value': 'load'})
        weather_clean = weather_clean.rename(columns={'value': 'temperature'})
        
        # Merge on datetime index
        merged_df = pd.merge(
            load_clean,
            weather_clean.drop(columns=['station_id'] if 'station_id' in weather_clean.columns else []),
            left_index=True,
            right_index=True,
            how='inner'
        )
        
        return merged_df
    
    def process_data(self, load_file_path: str, weather_file_path: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Complete data processing pipeline
        
        Args:
            load_file_path: Path to load data file
            weather_file_path: Path to weather data file
            
        Returns:
            Tuple of (processed_dataframe, processing_report)
        """
        processing_report = {
            'load_validation': {},
            'weather_validation': {},
            'processing_steps': [],
            'final_data_shape': (0, 0),
            'success': False
        }
        
        try:
            # Load data
            st.info("Loading data files...")
            load_df = self.load_hourly_data(load_file_path, 'load')
            weather_df = self.load_hourly_data(weather_file_path, 'weather')
            
            # Validate data
            processing_report['load_validation'] = self.validate_data(load_df, 'load')
            processing_report['weather_validation'] = self.validate_data(weather_df, 'weather')
            processing_report['processing_steps'].append("Data loaded and validated")
            
            if len(load_df) == 0 or len(weather_df) == 0:
                st.error("One or both data files are empty or invalid")
                return pd.DataFrame(), processing_report
            
            # Clean data
            st.info("Cleaning data...")
            load_clean = self.clean_data(load_df, 'load')
            weather_clean = self.clean_data(weather_df, 'weather')
            processing_report['processing_steps'].append("Data cleaned")
            
            # Create features
            st.info("Creating features...")
            if self.config['analysis']['create_time_features']:
                load_clean = self.create_time_features(load_clean)
                weather_clean = self.create_time_features(weather_clean)
                processing_report['processing_steps'].append("Time features created")
            
            if self.config['analysis']['create_weather_derivatives']:
                weather_clean = self.create_weather_derivatives(weather_clean)
                processing_report['processing_steps'].append("Weather derivatives created")
            
            # Merge data
            st.info("Merging load and weather data...")
            merged_df = self.merge_load_weather(load_clean, weather_clean)
            processing_report['processing_steps'].append("Data merged")
            
            # Final processing
            self.processed_data = merged_df
            processing_report['final_data_shape'] = merged_df.shape
            processing_report['success'] = True
            
            st.success(f"Data processing completed successfully! Shape: {merged_df.shape}")
            
            return merged_df, processing_report
            
        except Exception as e:
            st.error(f"Error in data processing: {str(e)}")
            processing_report['error'] = str(e)
            return pd.DataFrame(), processing_report
    
    def get_data_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get comprehensive data summary
        
        Args:
            df: Processed DataFrame
            
        Returns:
            Dictionary with data summary statistics
        """
        if df.empty:
            return {}
        
        summary = {
            'basic_stats': {
                'total_records': len(df),
                'date_range': {
                    'start': df.index.min().strftime('%Y-%m-%d %H:%M'),
                    'end': df.index.max().strftime('%Y-%m-%d %H:%M'),
                    'duration_days': (df.index.max() - df.index.min()).days
                },
                'data_completeness': (df.notna().sum() / len(df) * 100).to_dict()
            },
            'load_stats': {
                'mean': df['load'].mean(),
                'median': df['load'].median(),
                'std': df['load'].std(),
                'min': df['load'].min(),
                'max': df['load'].max(),
                'peak_load': df['load'].max(),
                'min_load': df['load'].min(),
                'load_factor': df['load'].mean() / df['load'].max()
            },
            'temperature_stats': {
                'mean': df['temperature'].mean(),
                'median': df['temperature'].median(),
                'std': df['temperature'].std(),
                'min': df['temperature'].min(),
                'max': df['temperature'].max()
            }
        }
        
        # Correlation analysis
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        corr_matrix = df[numeric_cols].corr()
        summary['correlations'] = {
            'load_temperature': corr_matrix.loc['load', 'temperature'] if 'temperature' in corr_matrix.columns else None
        }
        
        return summary