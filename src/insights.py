"""
Insights Module for Load and Weather Analysis
Automated insight generation and business intelligence
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple, Optional
import yaml
from datetime import datetime, timedelta
from src.utils import format_large_number, calculate_percentage_change


class InsightGenerator:
    """
    Automated insight generation for load and weather analysis
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize with configuration"""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.insights = []
        self.executive_summary = {}
    
    def generate_all_insights(self, df: pd.DataFrame, analysis_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate comprehensive insights from data and analysis results
        
        Args:
            df: Processed DataFrame
            analysis_results: Results from various analyses
            
        Returns:
            Dictionary with all insights
        """
        self.insights = []
        
        # Generate different types of insights
        self._generate_load_pattern_insights(df, analysis_results)
        self._generate_weather_correlation_insights(df, analysis_results)
        self._generate_peak_demand_insights(df, analysis_results)
        self._generate_efficiency_insights(df, analysis_results)
        self._generate_anomaly_insights(df, analysis_results)
        self._generate_seasonal_insights(df, analysis_results)
        self._generate_operational_insights(df, analysis_results)
        
        # Create executive summary
        self._create_executive_summary(df, analysis_results)
        
        return {
            'insights': self.insights,
            'executive_summary': self.executive_summary,
            'key_findings': self._extract_key_findings(),
            'recommendations': self._generate_recommendations(df, analysis_results)
        }
    
    def _generate_load_pattern_insights(self, df: pd.DataFrame, analysis_results: Dict[str, Any]):
        """Generate insights about load patterns"""
        
        # Time series analysis insights
        if 'time_series_analysis' in analysis_results:
            ts_analysis = analysis_results['time_series_analysis']
            
            # Basic statistics insight
            if 'basic_stats' in ts_analysis:
                stats = ts_analysis['basic_stats']
                cv = stats.get('coefficient_of_variation', 0)
                
                if cv < 0.15:
                    variability_desc = "very stable"
                elif cv < 0.3:
                    variability_desc = "moderately variable"
                else:
                    variability_desc = "highly variable"
                
                self.insights.append({
                    'category': 'Load Patterns',
                    'title': 'Load Variability Assessment',
                    'description': f"The load shows {variability_desc} behavior with a coefficient of variation of {cv:.2%}. "
                                 f"The load ranges from {format_large_number(stats['min'])}W to {format_large_number(stats['max'])}W, "
                                 f"with an average of {format_large_number(stats['mean'])}W.",
                    'significance': 'Medium' if 0.15 <= cv <= 0.3 else 'High',
                    'impact': 'Operational Planning'
                })
            
            # Pattern analysis insights
            if 'patterns' in ts_analysis:
                patterns = ts_analysis['patterns']
                
                # Hourly patterns
                if 'hourly' in patterns:
                    hourly = patterns['hourly']
                    peak_hour = hourly.get('peak_hour', 'N/A')
                    min_hour = hourly.get('min_hour', 'N/A')
                    
                    self.insights.append({
                        'category': 'Load Patterns',
                        'title': 'Daily Load Cycle',
                        'description': f"Peak demand consistently occurs at hour {peak_hour}, while minimum load is observed at hour {min_hour}. "
                                     f"This represents a typical daily cycle with a peak-to-minimum ratio of "
                                     f"{hourly.get('peak_load', 0) / hourly.get('min_load', 1):.1f}:1.",
                        'significance': 'High',
                        'impact': 'Resource Planning'
                    })
                
                # Weekly patterns
                if 'daily' in patterns:
                    daily = patterns['daily']
                    weekend_vs_weekday = daily.get('weekend_vs_weekday', {})
                    
                    if weekend_vs_weekday:
                        weekday_avg = weekend_vs_weekday.get('weekday_avg', 0)
                        weekend_avg = weekend_vs_weekday.get('weekend_avg', 0)
                        
                        if weekday_avg > 0:
                            ratio = weekend_avg / weekday_avg
                            
                            if ratio < 0.9:
                                pattern_desc = "significantly lower weekend demand"
                            elif ratio > 1.1:
                                pattern_desc = "higher weekend demand"
                            else:
                                pattern_desc = "similar weekend and weekday demand"
                            
                            self.insights.append({
                                'category': 'Load Patterns',
                                'title': 'Weekend vs Weekday Demand',
                                'description': f"The analysis reveals {pattern_desc}. Weekend load averages "
                                             f"{format_large_number(weekend_avg)}W compared to weekday average of "
                                             f"{format_large_number(weekday_avg)}W (ratio: {ratio:.2f}).",
                                'significance': 'Medium' if 0.9 <= ratio <= 1.1 else 'High',
                                'impact': 'Demand Forecasting'
                            })
    
    def _generate_weather_correlation_insights(self, df: pd.DataFrame, analysis_results: Dict[str, Any]):
        """Generate insights about weather-load correlation"""
        
        if 'weather_correlation_analysis' in analysis_results:
            weather_analysis = analysis_results['weather_correlation_analysis']
            
            # Basic correlation insight
            if 'basic_correlation' in weather_analysis:
                corr_data = weather_analysis['basic_correlation']
                correlation = corr_data.get('correlation', 0)
                is_significant = corr_data.get('significant', False)
                
                if abs(correlation) < 0.3:
                    strength = "weak"
                elif abs(correlation) < 0.7:
                    strength = "moderate"
                else:
                    strength = "strong"
                
                direction = "positive" if correlation > 0 else "negative"
                significance_text = "statistically significant" if is_significant else "not statistically significant"
                
                self.insights.append({
                    'category': 'Weather Correlation',
                    'title': 'Temperature-Load Relationship',
                    'description': f"There is a {strength} {direction} correlation ({correlation:.3f}) between temperature and load, "
                                 f"which is {significance_text}. This suggests that temperature changes "
                                 f"{'do' if is_significant else 'do not'} have a meaningful impact on electricity demand.",
                    'significance': 'High' if is_significant and abs(correlation) > 0.5 else 'Medium',
                    'impact': 'Demand Forecasting'
                })
            
            # Temperature sensitivity insight
            if 'temperature_sensitivity' in weather_analysis:
                sensitivity = weather_analysis['temperature_sensitivity']
                
                if 'sensitivity_analysis' in sensitivity and 'load_per_degree' in sensitivity['sensitivity_analysis']:
                    load_per_degree = sensitivity['sensitivity_analysis']['load_per_degree']
                    r_squared = sensitivity['sensitivity_analysis'].get('r_squared', 0)
                    
                    self.insights.append({
                        'category': 'Weather Correlation',
                        'title': 'Temperature Sensitivity',
                        'description': f"Load changes by approximately {format_large_number(abs(load_per_degree))}W per degree Fahrenheit "
                                     f"temperature change. The linear relationship explains {r_squared:.1%} of the load variation, "
                                     f"indicating {'strong' if r_squared > 0.7 else 'moderate' if r_squared > 0.4 else 'weak'} "
                                     f"temperature dependence.",
                        'significance': 'High' if r_squared > 0.5 else 'Medium',
                        'impact': 'Capacity Planning'
                    })
            
            # Degree day analysis insight
            if 'degree_day_analysis' in weather_analysis:
                dd_analysis = weather_analysis['degree_day_analysis']
                
                heating_corr = dd_analysis.get('heating_degree_days', {}).get('correlation', 0)
                cooling_corr = dd_analysis.get('cooling_degree_days', {}).get('correlation', 0)
                
                if abs(heating_corr) > abs(cooling_corr):
                    dominant_factor = "heating"
                    dominant_corr = heating_corr
                else:
                    dominant_factor = "cooling"
                    dominant_corr = cooling_corr
                
                self.insights.append({
                    'category': 'Weather Correlation',
                    'title': 'Heating vs Cooling Demand',
                    'description': f"The analysis shows that {dominant_factor} demand is the dominant weather-driven factor "
                                 f"with a correlation of {dominant_corr:.3f}. This suggests the service area has "
                                 f"{'heating' if dominant_factor == 'heating' else 'cooling'}-dominated load characteristics.",
                    'significance': 'High' if abs(dominant_corr) > 0.5 else 'Medium',
                    'impact': 'Infrastructure Planning'
                })
    
    def _generate_peak_demand_insights(self, df: pd.DataFrame, analysis_results: Dict[str, Any]):
        """Generate insights about peak demand patterns"""
        
        # Load factor analysis insights
        if 'load_factor_analysis' in analysis_results:
            lf_analysis = analysis_results['load_factor_analysis']
            
            overall_lf = lf_analysis.get('overall_load_factor', 0)
            
            if overall_lf > 0.8:
                efficiency_desc = "very efficient"
            elif overall_lf > 0.6:
                efficiency_desc = "moderately efficient"
            else:
                efficiency_desc = "inefficient"
            
            self.insights.append({
                'category': 'Peak Demand',
                'title': 'System Load Factor',
                'description': f"The overall load factor is {overall_lf:.1%}, indicating {efficiency_desc} utilization "
                             f"of the electrical system. {'This suggests good load management and efficient resource utilization.' if overall_lf > 0.7 else 'There is significant opportunity for load management improvements.'}",
                'significance': 'High',
                'impact': 'Economic Efficiency'
            })
            
            # Peak demand timing insights
            if 'peak_demand_analysis' in lf_analysis:
                peak_analysis = lf_analysis['peak_demand_analysis']
                peak_hours_dist = peak_analysis.get('peak_hours_distribution', {})
                
                if peak_hours_dist:
                    most_common_peak_hour = max(peak_hours_dist, key=peak_hours_dist.get)
                    peak_frequency = peak_hours_dist[most_common_peak_hour]
                    
                    self.insights.append({
                        'category': 'Peak Demand',
                        'title': 'Peak Demand Timing',
                        'description': f"Peak demand events most commonly occur at hour {most_common_peak_hour} "
                                     f"({peak_frequency} occurrences). This consistent timing pattern enables "
                                     f"predictable demand response and resource allocation strategies.",
                        'significance': 'High',
                        'impact': 'Operational Planning'
                    })
    
    def _generate_efficiency_insights(self, df: pd.DataFrame, analysis_results: Dict[str, Any]):
        """Generate insights about system efficiency"""
        
        if 'load_factor_analysis' in analysis_results:
            lf_analysis = analysis_results['load_factor_analysis']
            
            peak_to_avg = lf_analysis.get('peak_to_average_ratio', 1)
            peak_to_min = lf_analysis.get('peak_to_minimum_ratio', 1)
            
            # Peak-to-average ratio insight
            if peak_to_avg > 3:
                ratio_assessment = "high variability"
                efficiency_impact = "This indicates significant capacity requirements to meet peak demand."
            elif peak_to_avg > 2:
                ratio_assessment = "moderate variability"
                efficiency_impact = "This suggests balanced load characteristics with manageable peak requirements."
            else:
                ratio_assessment = "low variability"
                efficiency_impact = "This indicates very stable demand with efficient capacity utilization."
            
            self.insights.append({
                'category': 'System Efficiency',
                'title': 'Demand Variability Assessment',
                'description': f"The peak-to-average ratio is {peak_to_avg:.1f}, indicating {ratio_assessment}. "
                             f"{efficiency_impact} The peak-to-minimum ratio of {peak_to_min:.1f} further "
                             f"demonstrates the system's load range characteristics.",
                'significance': 'High',
                'impact': 'Capacity Planning'
            })
    
    def _generate_anomaly_insights(self, df: pd.DataFrame, analysis_results: Dict[str, Any]):
        """Generate insights about anomalies and unusual patterns"""
        
        if 'anomaly_detection' in analysis_results:
            anomaly_data = analysis_results['anomaly_detection']
            
            if 'statistical_anomalies' in anomaly_data:
                stat_anomalies = anomaly_data['statistical_anomalies']
                load_anomaly_pct = stat_anomalies.get('load_anomalies', {}).get('percentage', 0)
                
                if load_anomaly_pct > 5:
                    anomaly_level = "high number of"
                    concern_level = "significant attention"
                elif load_anomaly_pct > 2:
                    anomaly_level = "moderate number of"
                    concern_level = "monitoring"
                else:
                    anomaly_level = "few"
                    concern_level = "minimal concern"
                
                self.insights.append({
                    'category': 'Data Quality',
                    'title': 'Anomaly Detection Results',
                    'description': f"The analysis identified a {anomaly_level} statistical anomalies ({load_anomaly_pct:.1%} of data points), "
                                 f"requiring {concern_level}. These anomalies could indicate measurement errors, "
                                 f"unusual operational conditions, or extraordinary demand events.",
                    'significance': 'High' if load_anomaly_pct > 5 else 'Medium',
                    'impact': 'Data Quality'
                })
    
    def _generate_seasonal_insights(self, df: pd.DataFrame, analysis_results: Dict[str, Any]):
        """Generate insights about seasonal patterns"""
        
        if 'season' in df.columns:
            seasonal_stats = df.groupby('season')['load'].agg(['mean', 'max', 'std']).round(1)
            
            if len(seasonal_stats) > 1:
                peak_season = seasonal_stats['mean'].idxmax()
                low_season = seasonal_stats['mean'].idxmin()
                
                peak_load = seasonal_stats.loc[peak_season, 'mean']
                low_load = seasonal_stats.loc[low_season, 'mean']
                seasonal_variation = (peak_load - low_load) / low_load * 100
                
                self.insights.append({
                    'category': 'Seasonal Patterns',
                    'title': 'Seasonal Load Variation',
                    'description': f"{peak_season} shows the highest average load ({format_large_number(peak_load)}W) "
                                 f"while {low_season} has the lowest ({format_large_number(low_load)}W). "
                                 f"This represents a {seasonal_variation:.1f}% seasonal variation, "
                                 f"{'indicating significant seasonal planning requirements.' if seasonal_variation > 20 else 'showing moderate seasonal effects.'}",
                    'significance': 'High' if seasonal_variation > 20 else 'Medium',
                    'impact': 'Seasonal Planning'
                })
    
    def _generate_operational_insights(self, df: pd.DataFrame, analysis_results: Dict[str, Any]):
        """Generate operational and business insights"""
        
        # Data coverage insight
        date_range = (df.index.max() - df.index.min()).days
        total_expected_hours = date_range * 24
        actual_hours = len(df)
        data_completeness = actual_hours / total_expected_hours * 100
        
        self.insights.append({
            'category': 'Data Coverage',
            'title': 'Dataset Completeness',
            'description': f"The dataset spans {date_range} days with {data_completeness:.1f}% data completeness "
                         f"({actual_hours:,} of {total_expected_hours:,} expected hourly records). "
                         f"{'This provides excellent coverage for reliable analysis.' if data_completeness > 95 else 'Some data gaps may affect analysis reliability.' if data_completeness > 80 else 'Significant data gaps require careful interpretation of results.'}",
            'significance': 'High' if data_completeness < 90 else 'Medium',
            'impact': 'Analysis Reliability'
        })
        
        # Energy consumption insight
        if len(df) > 0:
            total_energy_mwh = df['load'].sum() / 1000  # Convert MW to MWh (assuming hourly data)
            avg_daily_energy = total_energy_mwh / date_range if date_range > 0 else 0
            
            self.insights.append({
                'category': 'Energy Consumption',
                'title': 'Total Energy Usage',
                'description': f"Total energy consumption over the analysis period is {format_large_number(total_energy_mwh)} MWh, "
                             f"averaging {format_large_number(avg_daily_energy)} MWh per day. "
                             f"This information is crucial for energy procurement and carbon footprint calculations.",
                'significance': 'Medium',
                'impact': 'Business Planning'
            })
    
    def _create_executive_summary(self, df: pd.DataFrame, analysis_results: Dict[str, Any]):
        """Create executive summary with key metrics and findings"""
        
        # Basic metrics
        load_stats = df['load'].agg(['mean', 'min', 'max', 'std']).round(1)
        temp_stats = df['temperature'].agg(['mean', 'min', 'max', 'std']).round(1)
        
        # Key performance indicators
        load_factor = load_stats['mean'] / load_stats['max']
        peak_to_avg_ratio = load_stats['max'] / load_stats['mean']
        
        # Correlation
        load_temp_correlation = df['load'].corr(df['temperature'])
        
        self.executive_summary = {
            'analysis_period': {
                'start_date': df.index.min().strftime('%Y-%m-%d'),
                'end_date': df.index.max().strftime('%Y-%m-%d'),
                'duration_days': (df.index.max() - df.index.min()).days,
                'data_points': len(df)
            },
            'key_metrics': {
                'peak_load_mw': load_stats['max'],
                'average_load_mw': load_stats['mean'],
                'minimum_load_mw': load_stats['min'],
                'load_factor': load_factor,
                'peak_to_average_ratio': peak_to_avg_ratio,
                'load_volatility': load_stats['std'] / load_stats['mean'],
                'temperature_correlation': load_temp_correlation
            },
            'performance_assessment': {
                'load_factor_rating': self._rate_load_factor(load_factor),
                'demand_stability': self._assess_demand_stability(load_stats['std'] / load_stats['mean']),
                'weather_sensitivity': self._assess_weather_sensitivity(abs(load_temp_correlation)),
                'overall_score': self._calculate_overall_score(load_factor, load_stats['std'] / load_stats['mean'], abs(load_temp_correlation))
            },
            'key_findings': self._extract_key_findings()[:5],  # Top 5 findings
            'total_insights': len(self.insights)
        }
    
    def _extract_key_findings(self) -> List[str]:
        """Extract key findings from generated insights"""
        
        key_findings = []
        
        # Prioritize high-significance insights
        high_significance_insights = [insight for insight in self.insights if insight.get('significance') == 'High']
        
        for insight in high_significance_insights[:3]:  # Top 3 high-significance insights
            key_findings.append(f"{insight['title']}: {insight['description']}")
        
        # Add medium significance insights if needed
        if len(key_findings) < 5:
            medium_significance_insights = [insight for insight in self.insights if insight.get('significance') == 'Medium']
            
            for insight in medium_significance_insights[:5-len(key_findings)]:
                key_findings.append(f"{insight['title']}: {insight['description']}")
        
        return key_findings
    
    def _generate_recommendations(self, df: pd.DataFrame, analysis_results: Dict[str, Any]) -> List[Dict[str, str]]:
        """Generate actionable recommendations based on insights"""
        
        recommendations = []
        
        # Load factor recommendations
        if 'load_factor_analysis' in analysis_results:
            load_factor = analysis_results['load_factor_analysis'].get('overall_load_factor', 0)
            
            if load_factor < 0.6:
                recommendations.append({
                    'category': 'Efficiency Improvement',
                    'priority': 'High',
                    'recommendation': 'Implement demand response programs to improve load factor',
                    'expected_benefit': 'Reduce peak demand costs and improve system efficiency',
                    'implementation': 'Deploy time-of-use pricing, load shifting incentives, and energy storage'
                })
        
        # Weather correlation recommendations
        if 'weather_correlation_analysis' in analysis_results:
            correlation = analysis_results['weather_correlation_analysis'].get('basic_correlation', {}).get('correlation', 0)
            
            if abs(correlation) > 0.5:
                recommendations.append({
                    'category': 'Forecasting Enhancement',
                    'priority': 'High',
                    'recommendation': 'Integrate weather forecasting into demand prediction models',
                    'expected_benefit': 'Improve demand forecasting accuracy by 15-25%',
                    'implementation': 'Use temperature-based regression models and machine learning algorithms'
                })
        
        # Peak demand recommendations
        peak_to_avg = df['load'].max() / df['load'].mean()
        if peak_to_avg > 2.5:
            recommendations.append({
                'category': 'Peak Management',
                'priority': 'Medium',
                'recommendation': 'Develop peak shaving strategies to reduce demand spikes',
                'expected_benefit': 'Reduce infrastructure costs and improve grid stability',
                'implementation': 'Install battery storage, implement demand response, optimize HVAC systems'
            })
        
        # Data quality recommendations
        if 'anomaly_detection' in analysis_results:
            anomaly_pct = analysis_results['anomaly_detection'].get('statistical_anomalies', {}).get('load_anomalies', {}).get('percentage', 0)
            
            if anomaly_pct > 5:
                recommendations.append({
                    'category': 'Data Quality',
                    'priority': 'Medium',
                    'recommendation': 'Investigate and address data quality issues',
                    'expected_benefit': 'Improve analysis accuracy and operational reliability',
                    'implementation': 'Review metering systems, implement data validation, and establish quality control processes'
                })
        
        # General recommendations
        recommendations.append({
            'category': 'Continuous Monitoring',
            'priority': 'Low',
            'recommendation': 'Establish regular load and weather analysis reporting',
            'expected_benefit': 'Enable proactive management and trend identification',
            'implementation': 'Automate monthly analysis reports and set up alert systems for unusual patterns'
        })
        
        return recommendations
    
    def _rate_load_factor(self, load_factor: float) -> str:
        """Rate load factor performance"""
        if load_factor > 0.8:
            return "Excellent"
        elif load_factor > 0.7:
            return "Good"
        elif load_factor > 0.6:
            return "Fair"
        else:
            return "Poor"
    
    def _assess_demand_stability(self, cv: float) -> str:
        """Assess demand stability based on coefficient of variation"""
        if cv < 0.15:
            return "Very Stable"
        elif cv < 0.25:
            return "Stable"
        elif cv < 0.35:
            return "Moderate"
        else:
            return "Volatile"
    
    def _assess_weather_sensitivity(self, abs_correlation: float) -> str:
        """Assess weather sensitivity"""
        if abs_correlation > 0.7:
            return "High"
        elif abs_correlation > 0.4:
            return "Moderate"
        elif abs_correlation > 0.2:
            return "Low"
        else:
            return "Minimal"
    
    def _calculate_overall_score(self, load_factor: float, cv: float, abs_correlation: float) -> str:
        """Calculate overall performance score"""
        # Simple scoring system
        score = 0
        
        # Load factor score (0-40 points)
        if load_factor > 0.8:
            score += 40
        elif load_factor > 0.7:
            score += 30
        elif load_factor > 0.6:
            score += 20
        else:
            score += 10
        
        # Stability score (0-30 points)
        if cv < 0.15:
            score += 30
        elif cv < 0.25:
            score += 20
        elif cv < 0.35:
            score += 10
        else:
            score += 5
        
        # Weather sensitivity score (0-30 points)
        if abs_correlation > 0.7:
            score += 10  # High sensitivity can be problematic
        elif abs_correlation > 0.4:
            score += 20
        elif abs_correlation > 0.2:
            score += 30
        else:
            score += 25
        
        # Convert to letter grade
        if score >= 85:
            return "A (Excellent)"
        elif score >= 75:
            return "B (Good)"
        elif score >= 65:
            return "C (Fair)"
        elif score >= 55:
            return "D (Poor)"
        else:
            return "F (Critical)"