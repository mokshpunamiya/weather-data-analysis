"""
Visualization Module for Load and Weather Analysis
Professional charts and interactive visualizations using Plotly
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.figure_factory as ff
from typing import Dict, Any, List, Optional, Tuple
import yaml
import streamlit as st
from datetime import datetime, timedelta
import seaborn as sns
import matplotlib.pyplot as plt


class LoadWeatherVisualizer:
    """
    Professional visualization class for load and weather data
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize with configuration"""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        # Set up color schemes
        self.colors = {
            'primary': self.config['visualization']['primary_color'],
            'secondary': self.config['visualization']['secondary_color'],
            'accent': self.config['visualization']['accent_color'],
            'warning': self.config['visualization']['warning_color']
        }
        
        # Default chart settings
        self.chart_config = {
            'height': self.config['visualization']['chart_height'],
            'width': self.config['visualization']['chart_width'],
            'theme': self.config['visualization']['theme'],
            'font_size': self.config['visualization']['font_size'],
            'title_font_size': self.config['visualization']['title_font_size']
        }
    
    def create_load_time_series(self, df: pd.DataFrame, title: str = "Load Time Series") -> go.Figure:
        """
        Create interactive time series plot for load data
        
        Args:
            df: DataFrame with datetime index and load column
            title: Chart title
            
        Returns:
            Plotly figure
        """
        fig = go.Figure()
        
        # Main load line
        fig.add_trace(go.Scatter(
            x=df.index,
            y=df['load'],
            mode='lines',
            name='Load (MW)',
            line=dict(color=self.colors['primary'], width=1),
            hovertemplate='<b>%{x}</b><br>Load: %{y:.1f} MW<extra></extra>'
        ))
        
        # Add peak and minimum markers
        peak_idx = df['load'].idxmax()
        min_idx = df['load'].idxmin()
        
        fig.add_trace(go.Scatter(
            x=[peak_idx],
            y=[df.loc[peak_idx, 'load']],
            mode='markers',
            name='Peak Load',
            marker=dict(color=self.colors['warning'], size=10, symbol='star'),
            hovertemplate='<b>Peak Load</b><br>%{x}<br>%{y:.1f} MW<extra></extra>'
        ))
        
        fig.add_trace(go.Scatter(
            x=[min_idx],
            y=[df.loc[min_idx, 'load']],
            mode='markers',
            name='Minimum Load',
            marker=dict(color=self.colors['accent'], size=10, symbol='diamond'),
            hovertemplate='<b>Minimum Load</b><br>%{x}<br>%{y:.1f} MW<extra></extra>'
        ))
        
        # Update layout
        fig.update_layout(
            title=dict(text=title, font_size=self.chart_config['title_font_size']),
            xaxis_title="Date/Time",
            yaxis_title="Load (MW)",
            height=self.chart_config['height'],
            showlegend=True,
            hovermode='x unified',
            template=self.chart_config['theme']
        )
        
        return fig
    
    def create_load_temperature_scatter(self, df: pd.DataFrame, 
                                       title: str = "Load vs Temperature") -> go.Figure:
        """
        Create scatter plot of load vs temperature with trend line
        
        Args:
            df: DataFrame with load and temperature columns
            title: Chart title
            
        Returns:
            Plotly figure
        """
        # Create base scatter plot
        fig = px.scatter(
            df, 
            x='temperature', 
            y='load',
            color='hour' if 'hour' in df.columns else None,
            color_continuous_scale='viridis',
            title=title,
            labels={'temperature': 'Temperature (°F)', 'load': 'Load (MW)', 'hour': 'Hour of Day'},
            template=self.chart_config['theme']
        )
        
        # Add trend line
        z = np.polyfit(df['temperature'].dropna(), df.loc[df['temperature'].dropna().index, 'load'], 1)
        p = np.poly1d(z)
        temp_range = np.linspace(df['temperature'].min(), df['temperature'].max(), 100)
        
        fig.add_trace(go.Scatter(
            x=temp_range,
            y=p(temp_range),
            mode='lines',
            name='Trend Line',
            line=dict(color=self.colors['warning'], width=3, dash='dash'),
            hovertemplate='Trend Line<br>Temp: %{x:.1f}°F<br>Load: %{y:.1f} MW<extra></extra>'
        ))
        
        # Calculate and display correlation
        correlation = df['load'].corr(df['temperature'])
        fig.add_annotation(
            text=f"Correlation: {correlation:.3f}",
            xref="paper", yref="paper",
            x=0.02, y=0.98,
            showarrow=False,
            font=dict(size=14, color=self.colors['primary']),
            bgcolor="rgba(255,255,255,0.8)",
            bordercolor=self.colors['primary'],
            borderwidth=1
        )
        
        fig.update_layout(height=self.chart_config['height'])
        
        return fig
    
    def create_hourly_load_pattern(self, df: pd.DataFrame, 
                                  title: str = "Average Hourly Load Pattern") -> go.Figure:
        """
        Create hourly load pattern visualization
        
        Args:
            df: DataFrame with hour and load columns
            title: Chart title
            
        Returns:
            Plotly figure
        """
        # Check if hour column exists
        if 'hour' not in df.columns:
            # Create hour from datetime index if possible
            if isinstance(df.index, pd.DatetimeIndex):
                df = df.copy()
                df['hour'] = df.index.hour
            else:
                # Create empty figure with message
                fig = go.Figure()
                fig.add_annotation(
                    text="Hour data not available",
                    xref="paper", yref="paper",
                    x=0.5, y=0.5,
                    showarrow=False,
                    font=dict(size=16)
                )
                fig.update_layout(title=title, height=self.chart_config['height'])
                return fig
        
        # Calculate hourly statistics
        hourly_stats = df.groupby('hour')['load'].agg(['mean', 'std', 'min', 'max']).reset_index()
        
        fig = go.Figure()
        
        # Add error bars (std deviation)
        fig.add_trace(go.Scatter(
            x=hourly_stats['hour'],
            y=hourly_stats['mean'] + hourly_stats['std'],
            mode='lines',
            line=dict(width=0),
            showlegend=False,
            hoverinfo='skip'
        ))
        
        fig.add_trace(go.Scatter(
            x=hourly_stats['hour'],
            y=hourly_stats['mean'] - hourly_stats['std'],
            mode='lines',
            line=dict(width=0),
            fill='tonexty',
            fillcolor='rgba(31, 119, 180, 0.2)',
            name='±1 Std Dev',
            hoverinfo='skip'
        ))
        
        # Add mean line
        fig.add_trace(go.Scatter(
            x=hourly_stats['hour'],
            y=hourly_stats['mean'],
            mode='lines+markers',
            name='Average Load',
            line=dict(color=self.colors['primary'], width=3),
            marker=dict(size=6),
            hovertemplate='Hour: %{x}<br>Avg Load: %{y:.1f} MW<extra></extra>'
        ))
        
        # Add min/max range
        fig.add_trace(go.Scatter(
            x=hourly_stats['hour'],
            y=hourly_stats['max'],
            mode='lines',
            line=dict(color=self.colors['warning'], width=1, dash='dot'),
            name='Maximum',
            hovertemplate='Hour: %{x}<br>Max Load: %{y:.1f} MW<extra></extra>'
        ))
        
        fig.add_trace(go.Scatter(
            x=hourly_stats['hour'],
            y=hourly_stats['min'],
            mode='lines',
            line=dict(color=self.colors['accent'], width=1, dash='dot'),
            name='Minimum',
            hovertemplate='Hour: %{x}<br>Min Load: %{y:.1f} MW<extra></extra>'
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Hour of Day",
            yaxis_title="Load (MW)",
            height=self.chart_config['height'],
            xaxis=dict(tickmode='linear', tick0=0, dtick=2),
            template=self.chart_config['theme']
        )
        
        return fig
    
    def create_weekly_pattern_heatmap(self, df: pd.DataFrame, 
                                     title: str = "Weekly Load Pattern Heatmap") -> go.Figure:
        """
        Create heatmap of load patterns by hour and day of week
        
        Args:
            df: DataFrame with hour, day_of_week, and load columns
            title: Chart title
            
        Returns:
            Plotly figure
        """
        # Check if required columns exist
        if 'hour' not in df.columns or 'day_of_week' not in df.columns:
            # Try to create from datetime index
            if isinstance(df.index, pd.DatetimeIndex):
                df = df.copy()
                if 'hour' not in df.columns:
                    df['hour'] = df.index.hour
                if 'day_of_week' not in df.columns:
                    df['day_of_week'] = df.index.dayofweek
            else:
                # Create empty figure with message
                fig = go.Figure()
                fig.add_annotation(
                    text="Hour and day of week data not available",
                    xref="paper", yref="paper",
                    x=0.5, y=0.5,
                    showarrow=False,
                    font=dict(size=16)
                )
                fig.update_layout(title=title, height=self.chart_config['height'])
                return fig
        
        # Create pivot table for heatmap
        heatmap_data = df.pivot_table(
            values='load', 
            index='hour', 
            columns='day_of_week', 
            aggfunc='mean'
        )
        
        # Day names
        day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        heatmap_data.columns = [day_names[int(col)] for col in heatmap_data.columns]
        
        fig = go.Figure(data=go.Heatmap(
            z=heatmap_data.values,
            x=heatmap_data.columns,
            y=heatmap_data.index,
            colorscale='viridis',
            hovertemplate='<b>%{x}</b><br>Hour: %{y}<br>Avg Load: %{z:.1f} MW<extra></extra>',
            colorbar=dict(title="Load (MW)")
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Day of Week",
            yaxis_title="Hour of Day",
            height=self.chart_config['height'],
            template=self.chart_config['theme']
        )
        
        return fig
    
    def create_seasonal_comparison(self, df: pd.DataFrame, 
                                  title: str = "Seasonal Load Comparison") -> go.Figure:
        """
        Create seasonal comparison box plots
        
        Args:
            df: DataFrame with season and load columns
            title: Chart title
            
        Returns:
            Plotly figure
        """
        if 'season' not in df.columns:
            # Create a simple figure with message
            fig = go.Figure()
            fig.add_annotation(
                text="Season data not available",
                xref="paper", yref="paper",
                x=0.5, y=0.5,
                showarrow=False,
                font=dict(size=16)
            )
            fig.update_layout(title=title, height=self.chart_config['height'])
            return fig
        
        fig = go.Figure()
        
        seasons = ['Winter', 'Spring', 'Summer', 'Fall']
        colors = [self.colors['primary'], self.colors['secondary'], 
                 self.colors['accent'], self.colors['warning']]
        
        for i, season in enumerate(seasons):
            if season in df['season'].values:
                season_data = df[df['season'] == season]['load']
                
                fig.add_trace(go.Box(
                    y=season_data,
                    name=season,
                    marker_color=colors[i % len(colors)],
                    boxpoints='outliers',
                    hovertemplate=f'<b>{season}</b><br>Load: %{{y:.1f}} MW<extra></extra>'
                ))
        
        fig.update_layout(
            title=title,
            yaxis_title="Load (MW)",
            height=self.chart_config['height'],
            template=self.chart_config['theme']
        )
        
        return fig
    
    def create_temperature_distribution(self, df: pd.DataFrame, 
                                       title: str = "Temperature Distribution") -> go.Figure:
        """
        Create temperature distribution histogram
        
        Args:
            df: DataFrame with temperature column
            title: Chart title
            
        Returns:
            Plotly figure
        """
        fig = go.Figure()
        
        # Histogram
        fig.add_trace(go.Histogram(
            x=df['temperature'],
            nbinsx=30,
            name='Temperature Distribution',
            marker_color=self.colors['secondary'],
            opacity=0.7,
            hovertemplate='Temperature: %{x:.1f}°F<br>Count: %{y}<extra></extra>'
        ))
        
        # Add mean line
        mean_temp = df['temperature'].mean()
        fig.add_vline(
            x=mean_temp,
            line_dash="dash",
            line_color=self.colors['primary'],
            annotation_text=f"Mean: {mean_temp:.1f}°F",
            annotation_position="top left"
        )
        
        # Add median line
        median_temp = df['temperature'].median()
        fig.add_vline(
            x=median_temp,
            line_dash="dot",
            line_color=self.colors['accent'],
            annotation_text=f"Median: {median_temp:.1f}°F",
            annotation_position="top right"
        )
        
        fig.update_layout(
            title=title,
            xaxis_title="Temperature (°F)",
            yaxis_title="Frequency",
            height=self.chart_config['height'],
            template=self.chart_config['theme']
        )
        
        return fig
    
    def create_correlation_matrix(self, df: pd.DataFrame, 
                                 title: str = "Correlation Matrix") -> go.Figure:
        """
        Create correlation matrix heatmap
        
        Args:
            df: DataFrame with numeric columns
            title: Chart title
            
        Returns:
            Plotly figure
        """
        # Select numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        corr_matrix = df[numeric_cols].corr()
        
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale='RdBu',
            zmid=0,
            zmin=-1,
            zmax=1,
            hovertemplate='<b>%{x}</b> vs <b>%{y}</b><br>Correlation: %{z:.3f}<extra></extra>',
            colorbar=dict(title="Correlation")
        ))
        
        # Add correlation values as text
        annotations = []
        for i, row in enumerate(corr_matrix.values):
            for j, val in enumerate(row):
                annotations.append(
                    dict(
                        x=corr_matrix.columns[j],
                        y=corr_matrix.columns[i],
                        text=f"{val:.2f}",
                        showarrow=False,
                        font=dict(color="white" if abs(val) > 0.5 else "black")
                    )
                )
        
        fig.update_layout(
            title=title,
            annotations=annotations,
            height=self.chart_config['height'],
            template=self.chart_config['theme']
        )
        
        return fig
    
    def create_load_decomposition(self, decomposition_data: Dict[str, pd.Series], 
                                 title: str = "Load Decomposition") -> go.Figure:
        """
        Create time series decomposition plot
        
        Args:
            decomposition_data: Dictionary with trend, seasonal, residual series
            title: Chart title
            
        Returns:
            Plotly figure
        """
        if not decomposition_data or 'error' in decomposition_data:
            fig = go.Figure()
            fig.add_annotation(
                text="Decomposition data not available",
                xref="paper", yref="paper",
                x=0.5, y=0.5,
                showarrow=False,
                font=dict(size=16)
            )
            fig.update_layout(title=title, height=self.chart_config['height'])
            return fig
        
        # Create subplots
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=['Trend', 'Seasonal', 'Residual'],
            shared_xaxes=True,
            vertical_spacing=0.1
        )
        
        # Trend component
        if 'trend' in decomposition_data:
            fig.add_trace(
                go.Scatter(
                    x=decomposition_data['trend'].index,
                    y=decomposition_data['trend'].values,
                    mode='lines',
                    name='Trend',
                    line=dict(color=self.colors['primary']),
                    hovertemplate='%{x}<br>Trend: %{y:.1f}<extra></extra>'
                ),
                row=1, col=1
            )
        
        # Seasonal component
        if 'seasonal' in decomposition_data:
            fig.add_trace(
                go.Scatter(
                    x=decomposition_data['seasonal'].index,
                    y=decomposition_data['seasonal'].values,
                    mode='lines',
                    name='Seasonal',
                    line=dict(color=self.colors['secondary']),
                    hovertemplate='%{x}<br>Seasonal: %{y:.1f}<extra></extra>'
                ),
                row=2, col=1
            )
        
        # Residual component
        if 'residual' in decomposition_data:
            fig.add_trace(
                go.Scatter(
                    x=decomposition_data['residual'].index,
                    y=decomposition_data['residual'].values,
                    mode='lines',
                    name='Residual',
                    line=dict(color=self.colors['accent']),
                    hovertemplate='%{x}<br>Residual: %{y:.1f}<extra></extra>'
                ),
                row=3, col=1
            )
        
        fig.update_layout(
            title=title,
            height=800,  # Taller for subplots
            showlegend=False,
            template=self.chart_config['theme']
        )
        
        fig.update_xaxes(title_text="Date/Time", row=3, col=1)
        fig.update_yaxes(title_text="Load (MW)", row=1, col=1)
        fig.update_yaxes(title_text="Load (MW)", row=2, col=1)
        fig.update_yaxes(title_text="Load (MW)", row=3, col=1)
        
        return fig
    
    def create_peak_analysis_chart(self, df: pd.DataFrame, peak_data: Dict[str, Any],
                                  title: str = "Peak Load Analysis") -> go.Figure:
        """
        Create peak load analysis visualization
        
        Args:
            df: DataFrame with load data
            peak_data: Dictionary with peak analysis results
            title: Chart title
            
        Returns:
            Plotly figure
        """
        fig = go.Figure()
        
        # Load time series
        fig.add_trace(go.Scatter(
            x=df.index,
            y=df['load'],
            mode='lines',
            name='Load',
            line=dict(color=self.colors['primary'], width=1),
            opacity=0.7
        ))
        
        # Peak threshold line
        if 'peak_values' in peak_data and peak_data['peak_values']:
            threshold = np.percentile(peak_data['peak_values'], 50)  # Median of peaks
            fig.add_hline(
                y=threshold,
                line_dash="dash",
                line_color=self.colors['warning'],
                annotation_text=f"Peak Threshold: {threshold:.1f} MW"
            )
        
        # Mark peak points
        if 'peak_times' in peak_data and 'peak_values' in peak_data:
            peak_times = pd.to_datetime(peak_data['peak_times'])
            fig.add_trace(go.Scatter(
                x=peak_times,
                y=peak_data['peak_values'],
                mode='markers',
                name='Peak Points',
                marker=dict(
                    color=self.colors['warning'],
                    size=8,
                    symbol='star'
                ),
                hovertemplate='<b>Peak</b><br>%{x}<br>%{y:.1f} MW<extra></extra>'
            ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Date/Time",
            yaxis_title="Load (MW)",
            height=self.chart_config['height'],
            template=self.chart_config['theme']
        )
        
        return fig
    
    def create_anomaly_detection_chart(self, df: pd.DataFrame, anomaly_data: Dict[str, Any],
                                      title: str = "Anomaly Detection") -> go.Figure:
        """
        Create anomaly detection visualization
        
        Args:
            df: DataFrame with load data
            anomaly_data: Dictionary with anomaly detection results
            title: Chart title
            
        Returns:
            Plotly figure
        """
        fig = go.Figure()
        
        # Normal data points
        fig.add_trace(go.Scatter(
            x=df.index,
            y=df['load'],
            mode='lines',
            name='Normal Load',
            line=dict(color=self.colors['primary'], width=1)
        ))
        
        # Mark statistical anomalies if available
        if ('statistical_anomalies' in anomaly_data and 
            'load_anomalies' in anomaly_data['statistical_anomalies'] and
            'data' in anomaly_data['statistical_anomalies']['load_anomalies']):
            
            anomalies = anomaly_data['statistical_anomalies']['load_anomalies']['data']
            if anomalies:
                anomaly_df = pd.DataFrame(anomalies)
                if not anomaly_df.empty and 'datetime' in anomaly_df.columns:
                    fig.add_trace(go.Scatter(
                        x=pd.to_datetime(anomaly_df.index),
                        y=anomaly_df['load'],
                        mode='markers',
                        name='Statistical Anomalies',
                        marker=dict(
                            color=self.colors['warning'],
                            size=8,
                            symbol='x'
                        )
                    ))
        
        # Add control limits (mean ± 3 std)
        mean_load = df['load'].mean()
        std_load = df['load'].std()
        
        fig.add_hline(
            y=mean_load + 3 * std_load,
            line_dash="dot",
            line_color=self.colors['warning'],
            annotation_text="Upper Control Limit"
        )
        
        fig.add_hline(
            y=mean_load - 3 * std_load,
            line_dash="dot",
            line_color=self.colors['warning'],
            annotation_text="Lower Control Limit"
        )
        
        fig.update_layout(
            title=title,
            xaxis_title="Date/Time",
            yaxis_title="Load (MW)",
            height=self.chart_config['height'],
            template=self.chart_config['theme']
        )
        
        return fig
    
    def create_kpi_cards(self, summary_data: Dict[str, Any]) -> List[Dict[str, str]]:
        """
        Create KPI cards data for dashboard
        
        Args:
            summary_data: Dictionary with summary statistics
            
        Returns:
            List of KPI card dictionaries
        """
        kpi_cards = []
        
        if 'load_stats' in summary_data:
            load_stats = summary_data['load_stats']
            
            # Peak Load
            kpi_cards.append({
                'title': 'Peak Load',
                'value': f"{load_stats.get('peak_load', 0):.1f} MW",
                'delta': None,
                'help': 'Maximum load observed in the dataset'
            })
            
            # Average Load
            kpi_cards.append({
                'title': 'Average Load',
                'value': f"{load_stats.get('mean', 0):.1f} MW",
                'delta': None,
                'help': 'Mean load across all time periods'
            })
            
            # Load Factor
            kpi_cards.append({
                'title': 'Load Factor',
                'value': f"{load_stats.get('load_factor', 0):.2%}",
                'delta': None,
                'help': 'Ratio of average load to peak load'
            })
        
        if 'temperature_stats' in summary_data:
            temp_stats = summary_data['temperature_stats']
            
            # Average Temperature
            kpi_cards.append({
                'title': 'Avg Temperature',
                'value': f"{temp_stats.get('mean', 0):.1f}°F",
                'delta': None,
                'help': 'Mean temperature across all time periods'
            })
        
        if 'correlations' in summary_data:
            corr = summary_data['correlations'].get('load_temperature', 0)
            
            # Temperature Correlation
            kpi_cards.append({
                'title': 'Load-Temp Correlation',
                'value': f"{corr:.3f}",
                'delta': None,
                'help': 'Pearson correlation between load and temperature'
            })
        
        return kpi_cards
    
    def save_chart_as_html(self, fig: go.Figure, filename: str) -> str:
        """
        Save chart as HTML file
        
        Args:
            fig: Plotly figure
            filename: Output filename
            
        Returns:
            File path
        """
        filepath = f"outputs/{filename}.html"
        fig.write_html(filepath)
        return filepath
    
    def create_dual_axis_chart(self, df: pd.DataFrame, 
                              title: str = "Load and Temperature Over Time") -> go.Figure:
        """
        Create dual-axis chart for load and temperature
        
        Args:
            df: DataFrame with load and temperature columns
            title: Chart title
            
        Returns:
            Plotly figure with dual y-axes
        """
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        
        # Load on primary y-axis
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df['load'],
                name="Load",
                line=dict(color=self.colors['primary']),
                hovertemplate='%{x}<br>Load: %{y:.1f} MW<extra></extra>'
            ),
            secondary_y=False,
        )
        
        # Temperature on secondary y-axis
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df['temperature'],
                name="Temperature",
                line=dict(color=self.colors['secondary']),
                hovertemplate='%{x}<br>Temperature: %{y:.1f}°F<extra></extra>'
            ),
            secondary_y=True,
        )
        
        # Add figure title
        fig.update_layout(
            title_text=title,
            height=self.chart_config['height'],
            template=self.chart_config['theme']
        )
        
        # Set x-axis title
        fig.update_xaxes(title_text="Date/Time")
        
        # Set y-axes titles
        fig.update_yaxes(title_text="Load (MW)", secondary_y=False)
        fig.update_yaxes(title_text="Temperature (°F)", secondary_y=True)
        
        return fig