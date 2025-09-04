"""
Analysis Module for Load and Weather Data
Comprehensive time series analysis, weather correlation, and statistical analysis
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple, Optional
import yaml
from scipy import stats
from scipy.signal import find_peaks
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

try:
    from statsmodels.tsa.seasonal import seasonal_decompose
    from statsmodels.stats.diagnostic import het_white
    from statsmodels.stats.stattools import durbin_watson
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False


class LoadWeatherAnalyzer:
    """
    Comprehensive analyzer for load and weather data
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize with configuration"""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.data = None
        self.analysis_results = {}
    
    def set_data(self, df: pd.DataFrame):
        """Set the data for analysis"""
        self.data = df.copy()
        self.analysis_results = {}
    
    def time_series_analysis(self) -> Dict[str, Any]:
        """
        Comprehensive time series analysis of load data
        
        Returns:
            Dictionary with time series analysis results
        """
        if self.data is None or self.data.empty:
            return {}
        
        results = {}
        load_series = self.data['load']
        
        # Basic statistics
        results['basic_stats'] = {
            'mean': load_series.mean(),
            'median': load_series.median(),
            'std': load_series.std(),
            'min': load_series.min(),
            'max': load_series.max(),
            'skewness': load_series.skew(),
            'kurtosis': load_series.kurtosis(),
            'coefficient_of_variation': load_series.std() / load_series.mean()
        }
        
        # Decomposition analysis
        if HAS_STATSMODELS and len(load_series) >= 168:  # At least one week of hourly data
            try:
                # Ensure frequency is set for time series
                if not hasattr(load_series.index, 'freq') or load_series.index.freq is None:
                    load_series = load_series.asfreq('H')
                
                decomposition = seasonal_decompose(
                    load_series.dropna(), 
                    model='additive', 
                    period=24  # Daily seasonality
                )
                
                results['decomposition'] = {
                    'trend': decomposition.trend.dropna(),
                    'seasonal': decomposition.seasonal.dropna(),
                    'residual': decomposition.resid.dropna(),
                    'seasonal_strength': 1 - (decomposition.resid.var() / load_series.var()),
                    'trend_strength': 1 - (decomposition.resid.var() / (load_series - decomposition.seasonal).var())
                }
            except Exception as e:
                results['decomposition'] = {'error': str(e)}
        
        # Peak analysis
        results['peak_analysis'] = self._analyze_peaks(load_series)
        
        # Pattern analysis
        results['patterns'] = self._analyze_patterns()
        
        # Stationarity tests
        results['stationarity'] = self._test_stationarity(load_series)
        
        # Autocorrelation analysis
        results['autocorrelation'] = self._analyze_autocorrelation(load_series)
        
        return results
    
    def weather_correlation_analysis(self) -> Dict[str, Any]:
        """
        Analyze correlation between load and weather variables
        
        Returns:
            Dictionary with correlation analysis results
        """
        if self.data is None or self.data.empty:
            return {}
        
        results = {}
        
        # Basic correlation
        load_temp_corr = self.data['load'].corr(self.data['temperature'])
        corr_significance = self._test_correlation_significance(
            self.data['load'], self.data['temperature']
        )
        
        results['basic_correlation'] = {
            'correlation': load_temp_corr,
            'p_value': corr_significance['p_value'],
            'significant': corr_significance['significant'],
            'sample_size': len(self.data.dropna())
        }
        
        # Temperature sensitivity analysis
        results['temperature_sensitivity'] = self._analyze_temperature_sensitivity()
        
        # Degree day analysis
        if 'heating_dd' in self.data.columns and 'cooling_dd' in self.data.columns:
            results['degree_day_analysis'] = self._analyze_degree_days()
        
        # Threshold analysis
        results['threshold_analysis'] = self._analyze_temperature_thresholds()
        
        # Seasonal correlation
        results['seasonal_correlation'] = self._analyze_seasonal_correlation()
        
        # Weather impact modeling
        results['weather_impact_model'] = self._model_weather_impact()
        
        return results
    
    def statistical_analysis(self) -> Dict[str, Any]:
        """
        Comprehensive statistical analysis
        
        Returns:
            Dictionary with statistical analysis results
        """
        if self.data is None or self.data.empty:
            return {}
        
        results = {}
        
        # Distribution analysis
        results['distributions'] = self._analyze_distributions()
        
        # Outlier analysis
        results['outliers'] = self._analyze_outliers()
        
        # Confidence intervals
        results['confidence_intervals'] = self._calculate_confidence_intervals()
        
        # Hypothesis tests
        results['hypothesis_tests'] = self._perform_hypothesis_tests()
        
        # Regression diagnostics
        results['regression_diagnostics'] = self._regression_diagnostics()
        
        return results
    
    def load_factor_analysis(self) -> Dict[str, Any]:
        """
        Analyze load factors and efficiency metrics
        
        Returns:
            Dictionary with load factor analysis
        """
        if self.data is None or self.data.empty:
            return {}
        
        load_series = self.data['load']
        
        # Overall load factor
        overall_load_factor = load_series.mean() / load_series.max()
        
        # Time-based load factors
        time_based_lf = {}
        
        if 'hour' in self.data.columns:
            hourly_lf = self.data.groupby('hour')['load'].agg(['mean', 'max']).eval('load_factor = mean / max')
            time_based_lf['hourly'] = hourly_lf.to_dict()
        else:
            time_based_lf['hourly'] = {'error': 'Hour column not available'}
            
        daily_lf = self.data.groupby(self.data.index.date)['load'].agg(['mean', 'max']).eval('load_factor = mean / max')
        time_based_lf['daily'] = daily_lf['load_factor'].describe().to_dict()
        
        if 'month' in self.data.columns:
            monthly_lf = self.data.groupby('month')['load'].agg(['mean', 'max']).eval('load_factor = mean / max')
            time_based_lf['monthly'] = monthly_lf.to_dict()
        else:
            time_based_lf['monthly'] = {'error': 'Month column not available'}
        
        # Peak demand analysis
        peak_threshold = self.data['load'].quantile(0.95)
        peak_hours = self.data[self.data['load'] >= peak_threshold]
        
        # Peak hours distribution
        peak_hours_dist = {}
        if 'hour' in self.data.columns and len(peak_hours) > 0:
            peak_hours_dist = peak_hours['hour'].value_counts().to_dict()
        else:
            peak_hours_dist = {'error': 'Hour column not available or no peak hours found'}

        results = {
            'overall_load_factor': overall_load_factor,
            'peak_to_average_ratio': load_series.max() / load_series.mean(),
            'peak_to_minimum_ratio': load_series.max() / load_series.min(),
            'time_based_load_factors': time_based_lf,
            'peak_demand_analysis': {
                'peak_threshold_95th': peak_threshold,
                'hours_above_95th': len(peak_hours),
                'peak_hours_distribution': peak_hours_dist,
                'peak_temperature_stats': {
                    'mean_temp_at_peak': peak_hours['temperature'].mean() if len(peak_hours) > 0 else 0,
                    'temp_range_at_peak': [peak_hours['temperature'].min(), peak_hours['temperature'].max()] if len(peak_hours) > 0 else [0, 0]
                }
            }
        }
        
        return results
    
    def anomaly_detection(self) -> Dict[str, Any]:
        """
        Detect anomalies in load and temperature data
        
        Returns:
            Dictionary with anomaly detection results
        """
        if self.data is None or self.data.empty:
            return {}
        
        results = {}
        threshold = self.config['analysis']['anomaly_threshold']
        
        # Statistical outliers (Z-score method)
        load_zscore = np.abs(stats.zscore(self.data['load']))
        temp_zscore = np.abs(stats.zscore(self.data['temperature']))
        
        load_anomalies = self.data[load_zscore > threshold]
        temp_anomalies = self.data[temp_zscore > threshold]
        
        # IQR method
        load_Q1, load_Q3 = self.data['load'].quantile([0.25, 0.75])
        load_IQR = load_Q3 - load_Q1
        load_iqr_anomalies = self.data[
            (self.data['load'] < load_Q1 - 1.5 * load_IQR) | 
            (self.data['load'] > load_Q3 + 1.5 * load_IQR)
        ]
        
        # Pattern-based anomalies (deviation from expected hourly pattern)
        pattern_anomalies = pd.DataFrame()
        if 'hour' in self.data.columns:
            expected_hourly = self.data.groupby('hour')['load'].transform('median')
            hourly_deviation = np.abs(self.data['load'] - expected_hourly)
            pattern_anomalies = self.data[hourly_deviation > hourly_deviation.quantile(0.99)]
        
        results = {
            'statistical_anomalies': {
                'load_anomalies': {
                    'count': len(load_anomalies),
                    'percentage': len(load_anomalies) / len(self.data) * 100,
                    'data': load_anomalies[['load', 'temperature']].head(10).to_dict('records')
                },
                'temperature_anomalies': {
                    'count': len(temp_anomalies),
                    'percentage': len(temp_anomalies) / len(self.data) * 100,
                    'data': temp_anomalies[['load', 'temperature']].head(10).to_dict('records')
                }
            },
            'iqr_anomalies': {
                'count': len(load_iqr_anomalies),
                'percentage': len(load_iqr_anomalies) / len(self.data) * 100,
                'load_bounds': [load_Q1 - 1.5 * load_IQR, load_Q3 + 1.5 * load_IQR]
            },
            'pattern_anomalies': {
                'count': len(pattern_anomalies),
                'percentage': len(pattern_anomalies) / len(self.data) * 100 if len(self.data) > 0 else 0,
                'data': pattern_anomalies[['load', 'temperature'] + (['hour'] if 'hour' in pattern_anomalies.columns else [])].head(10).to_dict('records') if len(pattern_anomalies) > 0 else []
            }
        }
        
        return results
    
    def _analyze_peaks(self, series: pd.Series) -> Dict[str, Any]:
        """Analyze peaks in the load series"""
        # Find peaks
        peaks, properties = find_peaks(series.values, height=series.quantile(0.9))
        peak_times = series.iloc[peaks].index
        peak_values = series.iloc[peaks].values
        
        # Analyze peak characteristics
        peak_hours = [t.hour for t in peak_times]
        peak_days = [t.dayofweek for t in peak_times]
        
        return {
            'total_peaks': len(peaks),
            'peak_values': peak_values.tolist(),
            'peak_times': [t.strftime('%Y-%m-%d %H:%M') for t in peak_times],
            'common_peak_hours': pd.Series(peak_hours).value_counts().head().to_dict(),
            'common_peak_days': pd.Series(peak_days).value_counts().to_dict(),
            'average_peak_value': np.mean(peak_values),
            'peak_frequency_per_day': len(peaks) / (series.index.max() - series.index.min()).days
        }
    
    def _analyze_patterns(self) -> Dict[str, Any]:
        """Analyze load patterns"""
        patterns = {}
        
        # Hourly patterns
        if 'hour' in self.data.columns:
            hourly_stats = self.data.groupby('hour')['load'].agg(['mean', 'std', 'min', 'max'])
            patterns['hourly'] = {
                'peak_hour': hourly_stats['mean'].idxmax(),
                'min_hour': hourly_stats['mean'].idxmin(),
                'peak_load': hourly_stats['mean'].max(),
                'min_load': hourly_stats['mean'].min(),
                'variability': hourly_stats['std'].mean()
            }
        else:
            patterns['hourly'] = {'error': 'Hour column not available'}
        
        # Daily patterns
        if 'day_of_week' in self.data.columns:
            daily_stats = self.data.groupby('day_of_week')['load'].agg(['mean', 'std'])
            patterns['daily'] = {
                'peak_day': daily_stats['mean'].idxmax(),
                'min_day': daily_stats['mean'].idxmin(),
                'weekend_vs_weekday': {
                    'weekday_avg': self.data[self.data['day_of_week'] < 5]['load'].mean(),
                    'weekend_avg': self.data[self.data['day_of_week'] >= 5]['load'].mean()
                }
            }
        else:
            patterns['daily'] = {'error': 'Day of week column not available'}
        
        # Monthly patterns
        if 'month' in self.data.columns:
            monthly_stats = self.data.groupby('month')['load'].agg(['mean', 'std'])
            patterns['monthly'] = {
                'peak_month': monthly_stats['mean'].idxmax(),
                'min_month': monthly_stats['mean'].idxmin(),
                'seasonal_variation': monthly_stats['mean'].std()
            }
        
        return patterns
    
    def _test_stationarity(self, series: pd.Series) -> Dict[str, Any]:
        """Test for stationarity using ADF test"""
        try:
            from statsmodels.tsa.stattools import adfuller
            
            result = adfuller(series.dropna())
            
            return {
                'adf_statistic': result[0],
                'p_value': result[1],
                'critical_values': result[4],
                'is_stationary': result[1] < 0.05
            }
        except ImportError:
            return {'error': 'statsmodels not available for stationarity test'}
    
    def _analyze_autocorrelation(self, series: pd.Series, max_lags: int = 48) -> Dict[str, Any]:
        """Analyze autocorrelation structure"""
        try:
            from statsmodels.stats.diagnostic import acorr_ljungbox
            from statsmodels.tsa.stattools import acf
            
            # Ljung-Box test for autocorrelation
            lb_test = acorr_ljungbox(series.dropna(), lags=10, return_df=True)
            
            # Autocorrelation function
            autocorr = acf(series.dropna(), nlags=max_lags, fft=True)
            
            return {
                'ljung_box_test': {
                    'statistic': lb_test['lb_stat'].iloc[-1],
                    'p_value': lb_test['lb_pvalue'].iloc[-1],
                    'has_autocorrelation': lb_test['lb_pvalue'].iloc[-1] < 0.05
                },
                'significant_lags': [i for i, val in enumerate(autocorr) if abs(val) > 0.1 and i > 0][:10]
            }
        except ImportError:
            return {'error': 'statsmodels not available for autocorrelation analysis'}
    
    def _test_correlation_significance(self, x: pd.Series, y: pd.Series) -> Dict[str, float]:
        """Test statistical significance of correlation"""
        clean_data = pd.DataFrame({'x': x, 'y': y}).dropna()
        if len(clean_data) < 3:
            return {'correlation': 0, 'p_value': 1, 'significant': False}
        
        corr, p_value = stats.pearsonr(clean_data['x'], clean_data['y'])
        
        return {
            'correlation': corr,
            'p_value': p_value,
            'significant': p_value < self.config['analysis']['significance_level']
        }
    
    def _analyze_temperature_sensitivity(self) -> Dict[str, Any]:
        """Analyze load sensitivity to temperature changes"""
        # Calculate temperature bins
        temp_bins = pd.cut(self.data['temperature'], bins=10)
        temp_load_stats = self.data.groupby(temp_bins)['load'].agg(['mean', 'std', 'count'])
        
        # Calculate sensitivity (change in load per degree)
        temp_midpoints = [(interval.left + interval.right) / 2 for interval in temp_load_stats.index]
        load_means = temp_load_stats['mean'].values
        
        # Linear regression for sensitivity
        valid_idx = ~np.isnan(load_means)
        if sum(valid_idx) > 1:
            slope, intercept, r_value, p_value, std_err = stats.linregress(
                np.array(temp_midpoints)[valid_idx], 
                load_means[valid_idx]
            )
            
            sensitivity = {
                'load_per_degree': slope,
                'r_squared': r_value**2,
                'p_value': p_value,
                'significant': p_value < 0.05,
                'standard_error': std_err
            }
        else:
            sensitivity = {'error': 'Insufficient data for sensitivity analysis'}
        
        return {
            'temperature_binned_stats': temp_load_stats.to_dict(),
            'sensitivity_analysis': sensitivity,
            'temperature_range': {
                'min': self.data['temperature'].min(),
                'max': self.data['temperature'].max(),
                'mean': self.data['temperature'].mean()
            }
        }
    
    def _analyze_degree_days(self) -> Dict[str, Any]:
        """Analyze heating and cooling degree day relationships"""
        # Correlations with degree days
        heating_corr = self.data['load'].corr(self.data['heating_dd'])
        cooling_corr = self.data['load'].corr(self.data['cooling_dd'])
        
        # Regression models
        heating_model = LinearRegression()
        cooling_model = LinearRegression()
        
        # Fit models
        heating_X = self.data[['heating_dd']].dropna()
        heating_y = self.data.loc[heating_X.index, 'load']
        heating_model.fit(heating_X, heating_y)
        
        cooling_X = self.data[['cooling_dd']].dropna()
        cooling_y = self.data.loc[cooling_X.index, 'load']
        cooling_model.fit(cooling_X, cooling_y)
        
        return {
            'heating_degree_days': {
                'correlation': heating_corr,
                'coefficient': heating_model.coef_[0],
                'r_squared': heating_model.score(heating_X, heating_y),
                'total_hdd': self.data['heating_dd'].sum()
            },
            'cooling_degree_days': {
                'correlation': cooling_corr,
                'coefficient': cooling_model.coef_[0],
                'r_squared': cooling_model.score(cooling_X, cooling_y),
                'total_cdd': self.data['cooling_dd'].sum()
            },
            'base_temperature': self.config['analysis']['degree_day_base']
        }
    
    def _analyze_temperature_thresholds(self) -> Dict[str, Any]:
        """Identify temperature thresholds for heating and cooling"""
        # Group by temperature ranges and calculate load changes
        temp_sorted = self.data.sort_values('temperature')
        temp_sorted['load_change'] = temp_sorted['load'].diff()
        
        # Find potential threshold points (where load change rate changes significantly)
        window_size = max(24, len(temp_sorted) // 100)  # At least 24 hours or 1% of data
        temp_sorted['load_change_ma'] = temp_sorted['load_change'].rolling(window=window_size).mean()
        
        # Identify heating threshold (negative correlation becomes strong)
        heating_temps = temp_sorted[temp_sorted['temperature'] < 65]
        if len(heating_temps) > 0:
            heating_threshold = heating_temps.loc[
                heating_temps['load_change_ma'].idxmin(), 'temperature'
            ] if not heating_temps['load_change_ma'].isna().all() else None
        else:
            heating_threshold = None
        
        # Identify cooling threshold (positive correlation becomes strong)
        cooling_temps = temp_sorted[temp_sorted['temperature'] > 65]
        if len(cooling_temps) > 0:
            cooling_threshold = cooling_temps.loc[
                cooling_temps['load_change_ma'].idxmax(), 'temperature'
            ] if not cooling_temps['load_change_ma'].isna().all() else None
        else:
            cooling_threshold = None
        
        return {
            'heating_threshold': heating_threshold,
            'cooling_threshold': cooling_threshold,
            'base_temperature': 65,
            'threshold_analysis': {
                'heating_range': [temp_sorted['temperature'].min(), 65],
                'cooling_range': [65, temp_sorted['temperature'].max()],
                'analysis_method': 'moving_average_load_change'
            }
        }
    
    def _analyze_seasonal_correlation(self) -> Dict[str, Any]:
        """Analyze correlation by season"""
        if 'season' not in self.data.columns:
            return {}
        
        seasonal_corr = {}
        for season in self.data['season'].unique():
            if pd.notna(season):
                season_data = self.data[self.data['season'] == season]
                if len(season_data) > 10:  # Minimum data points for correlation
                    corr_result = self._test_correlation_significance(
                        season_data['load'], season_data['temperature']
                    )
                    seasonal_corr[season] = corr_result
        
        return seasonal_corr
    
    def _model_weather_impact(self) -> Dict[str, Any]:
        """Create simple models for weather impact on load"""
        # Simple linear model
        X = self.data[['temperature']].dropna()
        y = self.data.loc[X.index, 'load']
        
        model = LinearRegression()
        model.fit(X, y)
        
        predictions = model.predict(X)
        r2 = r2_score(y, predictions)
        rmse = np.sqrt(mean_squared_error(y, predictions))
        
        # Polynomial model (degree 2)
        from sklearn.preprocessing import PolynomialFeatures
        poly_features = PolynomialFeatures(degree=2)
        X_poly = poly_features.fit_transform(X)
        
        poly_model = LinearRegression()
        poly_model.fit(X_poly, y)
        
        poly_predictions = poly_model.predict(X_poly)
        poly_r2 = r2_score(y, poly_predictions)
        poly_rmse = np.sqrt(mean_squared_error(y, poly_predictions))
        
        return {
            'linear_model': {
                'coefficient': model.coef_[0],
                'intercept': model.intercept_,
                'r_squared': r2,
                'rmse': rmse
            },
            'polynomial_model': {
                'r_squared': poly_r2,
                'rmse': poly_rmse,
                'improvement_over_linear': poly_r2 - r2
            },
            'model_comparison': {
                'best_model': 'polynomial' if poly_r2 > r2 else 'linear',
                'r2_improvement': abs(poly_r2 - r2)
            }
        }
    
    def _analyze_distributions(self) -> Dict[str, Any]:
        """Analyze distributions of load and temperature"""
        load_dist = {
            'normality_test': stats.normaltest(self.data['load'].dropna()),
            'skewness': self.data['load'].skew(),
            'kurtosis': self.data['load'].kurtosis(),
            'quartiles': self.data['load'].quantile([0.25, 0.5, 0.75]).to_dict()
        }
        
        temp_dist = {
            'normality_test': stats.normaltest(self.data['temperature'].dropna()),
            'skewness': self.data['temperature'].skew(),
            'kurtosis': self.data['temperature'].kurtosis(),
            'quartiles': self.data['temperature'].quantile([0.25, 0.5, 0.75]).to_dict()
        }
        
        return {
            'load_distribution': load_dist,
            'temperature_distribution': temp_dist
        }
    
    def _analyze_outliers(self) -> Dict[str, Any]:
        """Comprehensive outlier analysis"""
        # Multiple methods for outlier detection
        load_series = self.data['load']
        temp_series = self.data['temperature']
        
        # Z-score method
        load_zscore = np.abs(stats.zscore(load_series))
        temp_zscore = np.abs(stats.zscore(temp_series))
        
        # IQR method
        load_q1, load_q3 = load_series.quantile([0.25, 0.75])
        temp_q1, temp_q3 = temp_series.quantile([0.25, 0.75])
        load_iqr = load_q3 - load_q1
        temp_iqr = temp_q3 - temp_q1
        
        return {
            'zscore_outliers': {
                'load_outliers': (load_zscore > 3).sum(),
                'temperature_outliers': (temp_zscore > 3).sum()
            },
            'iqr_outliers': {
                'load_outliers': ((load_series < load_q1 - 1.5 * load_iqr) | 
                                (load_series > load_q3 + 1.5 * load_iqr)).sum(),
                'temperature_outliers': ((temp_series < temp_q1 - 1.5 * temp_iqr) | 
                                       (temp_series > temp_q3 + 1.5 * temp_iqr)).sum()
            }
        }
    
    def _calculate_confidence_intervals(self) -> Dict[str, Any]:
        """Calculate confidence intervals for key metrics"""
        confidence_level = self.config['analysis']['confidence_level']
        alpha = 1 - confidence_level
        
        # Load mean confidence interval
        load_mean = self.data['load'].mean()
        load_sem = stats.sem(self.data['load'])
        load_ci = stats.t.interval(confidence_level, len(self.data)-1, load_mean, load_sem)
        
        # Temperature mean confidence interval  
        temp_mean = self.data['temperature'].mean()
        temp_sem = stats.sem(self.data['temperature'])
        temp_ci = stats.t.interval(confidence_level, len(self.data)-1, temp_mean, temp_sem)
        
        # Correlation confidence interval (Fisher's z-transformation)
        corr = self.data['load'].corr(self.data['temperature'])
        n = len(self.data.dropna())
        z = 0.5 * np.log((1 + corr) / (1 - corr))
        z_se = 1 / np.sqrt(n - 3)
        z_ci = stats.norm.interval(confidence_level, z, z_se)
        corr_ci = [(np.exp(2*z) - 1) / (np.exp(2*z) + 1) for z in z_ci]
        
        return {
            'load_mean_ci': load_ci,
            'temperature_mean_ci': temp_ci,
            'correlation_ci': corr_ci,
            'confidence_level': confidence_level
        }
    
    def _perform_hypothesis_tests(self) -> Dict[str, Any]:
        """Perform various hypothesis tests"""
        results = {}
        
        # Test if weekend load is different from weekday load
        if 'day_of_week' in self.data.columns:
            weekday_load = self.data[self.data['day_of_week'] < 5]['load']
            weekend_load = self.data[self.data['day_of_week'] >= 5]['load']
            
            if len(weekday_load) > 0 and len(weekend_load) > 0:
                weekend_test = stats.ttest_ind(weekday_load, weekend_load)
                results['weekend_vs_weekday'] = {
                    'statistic': weekend_test.statistic,
                    'p_value': weekend_test.pvalue,
                    'significant_difference': weekend_test.pvalue < 0.05
                }
            else:
                results['weekend_vs_weekday'] = {'error': 'Insufficient data for comparison'}
        else:
            results['weekend_vs_weekday'] = {'error': 'Day of week column not available'}
        
        # Test if correlation is significantly different from zero
        corr = self.data['load'].corr(self.data['temperature'])
        n = len(self.data.dropna())
        if n > 2 and not np.isnan(corr) and abs(corr) < 1:
            t_stat = corr * np.sqrt((n - 2) / (1 - corr**2))
            corr_p_value = 2 * (1 - stats.t.cdf(abs(t_stat), n - 2))
            results['correlation_significance'] = {
                'correlation': corr,
                'p_value': corr_p_value,
                'significant': corr_p_value < 0.05
            }
        else:
            results['correlation_significance'] = {'error': 'Cannot test correlation significance'}
        
        return results
    
    def _regression_diagnostics(self) -> Dict[str, Any]:
        """Perform regression diagnostics"""
        # Simple linear regression: load ~ temperature
        X = self.data[['temperature']].dropna()
        y = self.data.loc[X.index, 'load']
        
        model = LinearRegression()
        model.fit(X, y)
        predictions = model.predict(X)
        residuals = y - predictions
        
        # Durbin-Watson test for autocorrelation in residuals
        try:
            dw_stat = durbin_watson(residuals)
        except:
            dw_stat = None
        
        # Residual analysis
        residual_stats = {
            'mean': residuals.mean(),
            'std': residuals.std(),
            'skewness': residuals.skew(),
            'kurtosis': residuals.kurtosis(),
            'autocorrelation': residuals.autocorr() if len(residuals) > 1 else None
        }
        
        return {
            'model_fit': {
                'r_squared': model.score(X, y),
                'coefficient': model.coef_[0],
                'intercept': model.intercept_
            },
            'residual_analysis': residual_stats,
            'durbin_watson': dw_stat,
            'heteroscedasticity': 'test_not_available'  # Would need more advanced implementation
        }