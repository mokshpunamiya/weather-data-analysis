"""
Main Streamlit Dashboard for Load and Weather Analysis
Professional multi-page application for comprehensive data analysis
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from pathlib import Path
import sys
import yaml
import os
from datetime import datetime
import tempfile
import warnings
warnings.filterwarnings('ignore')

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from data_processor import DataProcessor
from analyzer import LoadWeatherAnalyzer
from visualizer import LoadWeatherVisualizer
from insights import InsightGenerator
from utils import load_config, validate_uploaded_file, format_large_number


# Page configuration
st.set_page_config(
    page_title="⚡ Load & Weather Analysis Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load configuration
@st.cache_data
def load_app_config():
    """Load application configuration"""
    return load_config()

config = load_app_config()

# Initialize session state
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'processed_data' not in st.session_state:
    st.session_state.processed_data = None
if 'analysis_results' not in st.session_state:
    st.session_state.analysis_results = {}
if 'insights_data' not in st.session_state:
    st.session_state.insights_data = {}
if 'selected_page' not in st.session_state:
    st.session_state.selected_page = "📊 Overview"

# Custom CSS for professional styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #2c3e50;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin-bottom: 1rem;
    }
    .insight-card {
        background-color: #fff;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border: 1px solid #dee2e6;
        margin-bottom: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .success-message {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
        padding: 1rem;
        border-radius: 0.25rem;
        margin-bottom: 1rem;
    }
    .warning-message {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        color: #856404;
        padding: 1rem;
        border-radius: 0.25rem;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

def main():
    """Main application function"""
    
    # App header
    st.markdown('<h1 class="main-header">⚡ Load & Weather Analysis Dashboard</h1>', unsafe_allow_html=True)
    
    # Sidebar for data upload and navigation
    with st.sidebar:
        st.markdown("## 📁 Data Upload")
        
        # File upload section
        load_file = st.file_uploader(
            "Upload Load Data",
            type=['csv', 'txt', 'xlsx'],
            help="CSV or Excel file with hourly load data (columns: zone_id, year, month, day, h1-h24)"
        )
        
        weather_file = st.file_uploader(
            "Upload Weather Data", 
            type=['csv', 'txt', 'xlsx'],
            help="CSV or Excel file with hourly temperature data (columns: station_id, year, month, day, h1-h24)"
        )
        
        # Process data button
        process_button = st.button("🔄 Process Data", type="primary")
        
        if process_button and load_file and weather_file:
            process_uploaded_data(load_file, weather_file)
        
        # Sample data option
        st.markdown("---")
        st.markdown("## 📊 Try Sample Data")
        if st.button("Load Sample Data"):
            load_sample_data()
        
        # Navigation
        if st.session_state.data_loaded:
            st.markdown("---")
            st.markdown("## 🧭 Navigation")
            
            page_options = [
                "📊 Overview",
                "📈 Time Series Analysis", 
                "🌡️ Weather Correlation",
                "📋 Detailed Reports"
            ]
            
            st.session_state.selected_page = st.selectbox(
                "Select Page", 
                page_options, 
                index=page_options.index(st.session_state.selected_page) if st.session_state.selected_page in page_options else 0
            )
    
    # Main content area - OUTSIDE of sidebar
    if not st.session_state.data_loaded:
        show_welcome_page()
    else:
        # Display selected page in main area
        if st.session_state.selected_page == "📊 Overview":
            show_overview_page()
        elif st.session_state.selected_page == "📈 Time Series Analysis":
            show_time_analysis_page()
        elif st.session_state.selected_page == "🌡️ Weather Correlation":
            show_weather_analysis_page()
        elif st.session_state.selected_page == "📋 Detailed Reports":
            show_reports_page()
    
def show_welcome_page():
    """Display welcome page with instructions"""
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("""
        ### 🎯 Welcome to the Load & Weather Analysis Dashboard
        
        This professional analysis platform provides comprehensive insights into electricity load patterns and their correlation with weather conditions.
        
        #### 🚀 Getting Started
        
        1. **Upload Your Data**: Use the sidebar to upload your load and weather data files
        2. **Sample Data**: Try the sample data to explore features
        3. **Analysis**: Get automated insights, visualizations, and reports
        
        #### 📋 Data Format Requirements
        
        **Load Data**: CSV/Excel with columns:
        - `zone_id`: Zone identifier
        - `year`, `month`, `day`: Date components  
        - `h1` through `h24`: Hourly load values (MW)
        
        **Weather Data**: CSV/Excel with columns:
        - `station_id`: Weather station identifier
        - `year`, `month`, `day`: Date components
        - `h1` through `h24`: Hourly temperature values (°F)
        
        #### ✨ Key Features
        
        - 📊 **Executive Dashboard**: KPIs and key insights
        - 📈 **Time Series Analysis**: Patterns, trends, and decomposition
        - 🌡️ **Weather Correlation**: Temperature sensitivity analysis
        - 📋 **Professional Reports**: Export-ready analysis reports
        - 🔍 **Anomaly Detection**: Identify unusual patterns
        - 💡 **AI-Powered Insights**: Automated findings and recommendations
        """)
        
        # Sample data preview
        st.markdown("---")
        st.markdown("### 📋 Sample Data Preview")
        
        col_load, col_weather = st.columns(2)
        
        with col_load:
            st.markdown("**Load Data Sample:**")
            if os.path.exists("data/sample/load_data_sample.txt"):
                sample_load = pd.read_csv("data/sample/load_data_sample.txt").head(3)
                st.dataframe(sample_load, use_container_width=True)
        
        with col_weather:
            st.markdown("**Weather Data Sample:**")
            if os.path.exists("data/sample/weather_data_sample.txt"):
                sample_weather = pd.read_csv("data/sample/weather_data_sample.txt").head(3)
                st.dataframe(sample_weather, use_container_width=True)

def process_uploaded_data(load_file, weather_file):
    """Process uploaded data files"""
    
    try:
        with st.spinner("Processing uploaded data..."):
            # Save uploaded files temporarily
            with tempfile.NamedTemporaryFile(mode='wb', suffix='.csv', delete=False) as tmp_load:
                tmp_load.write(load_file.getbuffer())
                load_path = tmp_load.name
            
            with tempfile.NamedTemporaryFile(mode='wb', suffix='.csv', delete=False) as tmp_weather:
                tmp_weather.write(weather_file.getbuffer())
                weather_path = tmp_weather.name
            
            # Process data
            processor = DataProcessor()
            processed_data, processing_report = processor.process_data(load_path, weather_path)
            
            if processing_report['success'] and not processed_data.empty:
                st.session_state.processed_data = processed_data
                st.session_state.data_loaded = True
                
                # Run analysis
                run_comprehensive_analysis(processed_data)
                
                st.success(f"✅ Data processed successfully! Shape: {processed_data.shape}")
                st.balloons()
                
            else:
                st.error("❌ Failed to process data. Please check file format and try again.")
                
            # Clean up temporary files
            os.unlink(load_path)
            os.unlink(weather_path)
            
    except Exception as e:
        st.error(f"❌ Error processing data: {str(e)}")

def load_sample_data():
    """Load and process sample data"""
    
    try:
        with st.spinner("Loading sample data..."):
            processor = DataProcessor()
            processed_data, processing_report = processor.process_data(
                "data/sample/load_data_sample.txt",
                "data/sample/weather_data_sample.txt"
            )
            
            if processing_report['success'] and not processed_data.empty:
                st.session_state.processed_data = processed_data
                st.session_state.data_loaded = True
                
                # Run analysis
                run_comprehensive_analysis(processed_data)
                
                st.success("✅ Sample data loaded successfully!")
                st.rerun()
                
            else:
                st.error("❌ Failed to load sample data.")
                
    except Exception as e:
        st.error(f"❌ Error loading sample data: {str(e)}")

def run_comprehensive_analysis(processed_data):
    """Run comprehensive analysis on processed data"""
    
    # Initialize analyzer
    analyzer = LoadWeatherAnalyzer()
    analyzer.set_data(processed_data)
    
    # Run all analyses
    analysis_results = {}
    
    # Time series analysis
    analysis_results['time_series_analysis'] = analyzer.time_series_analysis()
    
    # Weather correlation analysis
    analysis_results['weather_correlation_analysis'] = analyzer.weather_correlation_analysis()
    
    # Statistical analysis
    analysis_results['statistical_analysis'] = analyzer.statistical_analysis()
    
    # Load factor analysis
    analysis_results['load_factor_analysis'] = analyzer.load_factor_analysis()
    
    # Anomaly detection
    analysis_results['anomaly_detection'] = analyzer.anomaly_detection()
    
    # Generate insights
    insight_generator = InsightGenerator()
    insights_data = insight_generator.generate_all_insights(processed_data, analysis_results)
    
    # Store in session state
    st.session_state.analysis_results = analysis_results
    st.session_state.insights_data = insights_data

def show_overview_page():
    """Display executive overview page"""
    
    st.markdown('<h2 class="sub-header">📊 Executive Overview</h2>', unsafe_allow_html=True)
    
    data = st.session_state.processed_data
    insights = st.session_state.insights_data
    
    if data is None or data.empty:
        st.warning("No data available. Please upload data first.")
        return
    
    # KPI Cards
    st.markdown("### 📈 Key Performance Indicators")
    
    if 'executive_summary' in insights:
        exec_summary = insights['executive_summary']
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            peak_load = exec_summary.get('key_metrics', {}).get('peak_load_mw', 0)
            st.metric(
                label="Peak Load",
                value=f"{peak_load:.1f} MW",
                help="Maximum load observed in the dataset"
            )
        
        with col2:
            avg_load = exec_summary.get('key_metrics', {}).get('average_load_mw', 0)
            st.metric(
                label="Average Load", 
                value=f"{avg_load:.1f} MW",
                help="Mean load across all time periods"
            )
        
        with col3:
            load_factor = exec_summary.get('key_metrics', {}).get('load_factor', 0)
            st.metric(
                label="Load Factor",
                value=f"{load_factor:.1%}",
                help="Ratio of average load to peak load"
            )
        
        with col4:
            correlation = exec_summary.get('key_metrics', {}).get('temperature_correlation', 0)
            st.metric(
                label="Load-Temp Correlation",
                value=f"{correlation:.3f}",
                help="Correlation between load and temperature"
            )
    
    # Key Insights
    st.markdown("### 💡 Key Insights")
    
    if 'insights' in insights and insights['insights']:
        # Display top 5 insights
        for i, insight in enumerate(insights['insights'][:5]):
            with st.expander(f"🔍 {insight['title']}", expanded=i < 2):
                st.markdown(f"**Category:** {insight['category']}")
                st.markdown(f"**Significance:** {insight['significance']}")
                st.markdown(f"**Impact:** {insight['impact']}")
                st.markdown(f"**Description:** {insight['description']}")
    
    # Quick visualizations
    st.markdown("### 📊 Quick Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Load time series
        visualizer = LoadWeatherVisualizer()
        fig_ts = visualizer.create_load_time_series(data.head(168))  # First week
        st.plotly_chart(fig_ts, use_container_width=True)
    
    with col2:
        # Load vs temperature scatter
        fig_scatter = visualizer.create_load_temperature_scatter(data.sample(min(1000, len(data))))
        st.plotly_chart(fig_scatter, use_container_width=True)

def show_time_analysis_page():
    """Display time series analysis page"""
    
    st.markdown('<h2 class="sub-header">📈 Time Series Analysis</h2>', unsafe_allow_html=True)
    
    data = st.session_state.processed_data
    analysis_results = st.session_state.analysis_results
    
    if data is None or data.empty:
        st.warning("No data available. Please upload data first.")
        return
    
    visualizer = LoadWeatherVisualizer()
    
    # Time series decomposition
    st.markdown("### 📊 Load Decomposition")
    
    if 'time_series_analysis' in analysis_results and 'decomposition' in analysis_results['time_series_analysis']:
        decomp_data = analysis_results['time_series_analysis']['decomposition']
        if 'error' not in decomp_data:
            fig_decomp = visualizer.create_load_decomposition(decomp_data)
            st.plotly_chart(fig_decomp, use_container_width=True)
        else:
            st.info("Decomposition analysis requires more data points.")
    
    # Hourly patterns
    st.markdown("### 🕐 Hourly Load Patterns")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_hourly = visualizer.create_hourly_load_pattern(data)
        st.plotly_chart(fig_hourly, use_container_width=True)
    
    with col2:
        fig_heatmap = visualizer.create_weekly_pattern_heatmap(data)
        st.plotly_chart(fig_heatmap, use_container_width=True)
    
    # Peak analysis
    st.markdown("### ⚡ Peak Demand Analysis")
    
    if 'time_series_analysis' in analysis_results and 'peak_analysis' in analysis_results['time_series_analysis']:
        peak_data = analysis_results['time_series_analysis']['peak_analysis']
        fig_peaks = visualizer.create_peak_analysis_chart(data, peak_data)
        st.plotly_chart(fig_peaks, use_container_width=True)
    
    # Anomaly detection
    st.markdown("### 🚨 Anomaly Detection")
    
    if 'anomaly_detection' in analysis_results:
        anomaly_data = analysis_results['anomaly_detection']
        fig_anomaly = visualizer.create_anomaly_detection_chart(data, anomaly_data)
        st.plotly_chart(fig_anomaly, use_container_width=True)

def show_weather_analysis_page():
    """Display weather correlation analysis page"""
    
    st.markdown('<h2 class="sub-header">🌡️ Weather Correlation Analysis</h2>', unsafe_allow_html=True)
    
    data = st.session_state.processed_data
    analysis_results = st.session_state.analysis_results
    
    if data is None or data.empty:
        st.warning("No data available. Please upload data first.")
        return
    
    visualizer = LoadWeatherVisualizer()
    
    # Temperature correlation
    st.markdown("### 🔗 Load-Temperature Relationship")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_scatter = visualizer.create_load_temperature_scatter(data)
        st.plotly_chart(fig_scatter, use_container_width=True)
    
    with col2:
        fig_dual = visualizer.create_dual_axis_chart(data.head(168))
        st.plotly_chart(fig_dual, use_container_width=True)
    
    # Seasonal analysis
    st.markdown("### 🍂 Seasonal Patterns")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_seasonal = visualizer.create_seasonal_comparison(data)
        st.plotly_chart(fig_seasonal, use_container_width=True)
    
    with col2:
        fig_temp_dist = visualizer.create_temperature_distribution(data)
        st.plotly_chart(fig_temp_dist, use_container_width=True)
    
    # Correlation matrix
    st.markdown("### 📊 Correlation Analysis")
    
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 2:
        fig_corr = visualizer.create_correlation_matrix(data[numeric_cols])
        st.plotly_chart(fig_corr, use_container_width=True)
    
    # Weather sensitivity insights
    if 'weather_correlation_analysis' in analysis_results:
        weather_analysis = analysis_results['weather_correlation_analysis']
        
        st.markdown("### 📋 Weather Sensitivity Summary")
        
        if 'temperature_sensitivity' in weather_analysis:
            sensitivity = weather_analysis['temperature_sensitivity']
            
            col1, col2, col3 = st.columns(3)
            
            if 'sensitivity_analysis' in sensitivity:
                sens_analysis = sensitivity['sensitivity_analysis']
                
                with col1:
                    load_per_degree = sens_analysis.get('load_per_degree', 0)
                    st.metric(
                        "Load Change per °F",
                        f"{load_per_degree:.2f} MW",
                        help="Change in load per degree Fahrenheit"
                    )
                
                with col2:
                    r_squared = sens_analysis.get('r_squared', 0)
                    st.metric(
                        "R-Squared",
                        f"{r_squared:.1%}",
                        help="Variance explained by temperature"
                    )
                
                with col3:
                    significance = "Yes" if sens_analysis.get('significant', False) else "No"
                    st.metric(
                        "Statistically Significant",
                        significance,
                        help="Whether the relationship is statistically significant"
                    )

def show_reports_page():
    """Display detailed reports page"""
    
    st.markdown('<h2 class="sub-header">📋 Detailed Reports</h2>', unsafe_allow_html=True)
    
    data = st.session_state.processed_data
    insights = st.session_state.insights_data
    analysis_results = st.session_state.analysis_results
    
    if data is None or data.empty:
        st.warning("No data available. Please upload data first.")
        return
    
    # Executive Summary Report
    st.markdown("### 📊 Executive Summary")
    
    if 'executive_summary' in insights:
        exec_summary = insights['executive_summary']
        
        # Analysis period
        period_info = exec_summary.get('analysis_period', {})
        st.markdown(f"""
        **Analysis Period:** {period_info.get('start_date', 'N/A')} to {period_info.get('end_date', 'N/A')} 
        ({period_info.get('duration_days', 0)} days, {period_info.get('data_points', 0):,} data points)
        """)
        
        # Performance assessment
        if 'performance_assessment' in exec_summary:
            perf = exec_summary['performance_assessment']
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Load Factor Rating", perf.get('load_factor_rating', 'N/A'))
            
            with col2:
                st.metric("Demand Stability", perf.get('demand_stability', 'N/A'))
            
            with col3:
                st.metric("Overall Score", perf.get('overall_score', 'N/A'))
    
    # Detailed Insights
    st.markdown("### 💡 All Insights")
    
    if insights and 'insights' in insights and insights['insights']:
        
        # Filter by category
        categories = list(set([insight['category'] for insight in insights['insights']]))
        selected_category = st.selectbox("Filter by Category", ['All'] + categories)
        
        filtered_insights = insights['insights']
        if selected_category != 'All':
            filtered_insights = [i for i in insights['insights'] if i['category'] == selected_category]
        
        for insight in filtered_insights:
            with st.expander(f"🔍 {insight['title']} ({insight['category']})"):
                col1, col2 = st.columns([3, 1])
                
                with col1:
                    st.markdown(f"**Description:** {insight['description']}")
                
                with col2:
                    st.markdown(f"**Significance:** {insight['significance']}")
                    st.markdown(f"**Impact:** {insight['impact']}")
    else:
        st.warning("No insights available. This could be due to:")
        st.markdown("""
        - Data processing issues
        - Analysis not completed
        - Insights generation failed
        
        **Basic Data Summary (if available):**
        """)
        
        # Show basic data summary if no insights
        if data is not None and not data.empty:
            st.markdown("#### 📊 Basic Statistics")
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Load Statistics:**")
                load_stats = data['load'].describe()
                st.dataframe(load_stats)
            
            with col2:
                st.markdown("**Temperature Statistics:**")
                temp_stats = data['temperature'].describe()
                st.dataframe(temp_stats)
            
            # Basic correlation
            correlation = data['load'].corr(data['temperature'])
            st.metric("Load-Temperature Correlation", f"{correlation:.3f}")
            
            # Date range
            st.markdown(f"**Data Period:** {data.index.min()} to {data.index.max()}")
            st.markdown(f"**Total Records:** {len(data):,}")
        else:
            st.error("No processed data available.")
    
    # Recommendations
    st.markdown("### 🎯 Recommendations")
    
    if 'recommendations' in insights and insights['recommendations']:
        for i, rec in enumerate(insights['recommendations']):
            with st.expander(f"💡 {rec['recommendation']} (Priority: {rec['priority']})"):
                st.markdown(f"**Category:** {rec['category']}")
                st.markdown(f"**Expected Benefit:** {rec['expected_benefit']}")
                st.markdown(f"**Implementation:** {rec['implementation']}")
    
    # Data Export
    st.markdown("### 📥 Data Export")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("Download Processed Data"):
            csv = data.to_csv(index=True)
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name=f"processed_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
    
    with col2:
        if st.button("Download Summary Report"):
            # Create summary report text
            report_text = f"""
LOAD & WEATHER ANALYSIS REPORT
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

EXECUTIVE SUMMARY
{'-'*50}
Analysis Period: {insights.get('executive_summary', {}).get('analysis_period', {}).get('start_date', 'N/A')} to {insights.get('executive_summary', {}).get('analysis_period', {}).get('end_date', 'N/A')}
Data Points: {insights.get('executive_summary', {}).get('analysis_period', {}).get('data_points', 0):,}

KEY METRICS
{'-'*50}
Peak Load: {insights.get('executive_summary', {}).get('key_metrics', {}).get('peak_load_mw', 0):.1f} MW
Average Load: {insights.get('executive_summary', {}).get('key_metrics', {}).get('average_load_mw', 0):.1f} MW
Load Factor: {insights.get('executive_summary', {}).get('key_metrics', {}).get('load_factor', 0):.1%}

KEY INSIGHTS
{'-'*50}
"""
            for insight in insights.get('insights', [])[:10]:
                report_text += f"\n• {insight['title']}: {insight['description']}\n"
            
            st.download_button(
                label="Download Report",
                data=report_text,
                file_name=f"analysis_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain"
            )
    
    with col3:
        st.markdown("*More export options coming soon*")

if __name__ == "__main__":
    main()