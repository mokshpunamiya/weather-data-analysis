# ⚡ Load & Weather Analysis Dashboard

A comprehensive, professional-grade analysis platform for electricity load patterns and weather correlation analysis. This system provides automated insights, interactive visualizations, and executive-ready reports for energy sector professionals.

## 🎯 Overview

This application delivers real, practical value through:

- **Executive Dashboard**: KPIs and automated business insights
- **Advanced Analytics**: Time series decomposition, statistical analysis, and anomaly detection
- **Weather Correlation**: Temperature sensitivity analysis and degree-day modeling
- **Professional Reports**: Export-ready analysis with actionable recommendations
- **Interactive Visualizations**: Professional charts built with Plotly
- **AI-Powered Insights**: Automated pattern recognition and business intelligence

## 🏗️ Project Structure

```
load_weather_analyzer/
├── main.py                    # Streamlit dashboard entry point
├── config.yaml               # Configuration settings
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── src/
│   ├── data_processor.py     # Data loading, cleaning, feature engineering
│   ├── analyzer.py           # Statistical and time series analysis
│   ├── visualizer.py         # Professional chart creation
│   ├── insights.py           # Automated insight generation
│   └── utils.py              # Helper functions
├── data/
│   ├── sample/              # Sample data files
│   │   ├── load_data_sample.txt
│   │   └── weather_data_sample.txt
│   └── uploads/             # User uploaded files
└── outputs/                 # Generated reports and exports
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- pip or conda for package management

### Installation

1. **Clone or download the project**
   ```bash
   cd load_weather_analyzer
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   streamlit run main.py
   ```

4. **Access the dashboard**
   - Open your browser to `http://localhost:8501`
   - Use sample data or upload your own files

## 📊 Data Format

### Load Data Format
CSV/Excel file with columns:
- `zone_id`: Zone identifier
- `year`, `month`, `day`: Date components
- `h1` through `h24`: Hourly load values in MW

Example:
```csv
zone_id,year,month,day,h1,h2,h3,...,h24
1,2004,1,1,11235.33,10966.67,11011.33,...,9833.33
```

### Weather Data Format
CSV/Excel file with columns:
- `station_id`: Weather station identifier
- `year`, `month`, `day`: Date components
- `h1` through `h24`: Hourly temperature values in °F

Example:
```csv
station_id,year,month,day,h1,h2,h3,...,h24
1,2004,1,1,46,46,45,...,41
```

## ✨ Key Features

### 📈 Advanced Analytics
- **Time Series Decomposition**: Trend, seasonal, and residual components
- **Peak Demand Analysis**: Identification and characterization of peak events
- **Load Factor Analysis**: System efficiency metrics and benchmarking
- **Anomaly Detection**: Statistical outlier identification using multiple methods
- **Autocorrelation Analysis**: Pattern recognition and stationarity testing

### 🌡️ Weather Correlation
- **Temperature Sensitivity**: Load change per degree temperature analysis
- **Degree Day Analysis**: Heating and cooling degree day correlations
- **Threshold Identification**: Automatic detection of heating/cooling thresholds
- **Seasonal Correlation**: Weather impact variation by season
- **Regression Modeling**: Linear and polynomial weather impact models

### 💡 Business Intelligence
- **Automated Insights**: AI-powered pattern recognition and business insights
- **Executive Summary**: C-suite ready performance assessment
- **Operational Recommendations**: Actionable suggestions for improvement
- **Performance Scoring**: Overall system performance rating
- **Benchmarking**: Load factor and efficiency comparisons

### 📊 Professional Visualizations
- **Interactive Time Series**: Load patterns with peak/minimum markers
- **Correlation Analysis**: Scatter plots with trend lines and statistics
- **Heatmaps**: Weekly and seasonal pattern visualization
- **Distribution Analysis**: Load and temperature histograms
- **Dual-Axis Charts**: Load and temperature overlay charts
- **Decomposition Plots**: Multi-panel time series component analysis

## 🎛️ Dashboard Pages

### 📊 Executive Overview
- Key Performance Indicators (KPIs)
- Top automated insights
- Quick analysis charts
- Performance summary

### 📈 Time Series Analysis
- Load decomposition visualization
- Hourly and weekly pattern analysis
- Peak demand identification
- Anomaly detection charts

### 🌡️ Weather Correlation
- Load-temperature relationship analysis
- Seasonal pattern comparison
- Correlation matrix visualization
- Weather sensitivity metrics

### 📋 Detailed Reports
- Comprehensive insight summaries
- Actionable recommendations
- Data export functionality
- Performance assessment

## ⚙️ Configuration

The `config.yaml` file allows customization of:

- **Analysis Parameters**: Seasonality detection, anomaly thresholds, correlation methods
- **Visualization Settings**: Colors, themes, chart dimensions
- **Data Processing**: Missing value handling, reasonable value ranges
- **Statistical Settings**: Confidence levels, significance thresholds

## 🔍 Analysis Capabilities

### Statistical Analysis
- Correlation analysis with significance testing
- Distribution analysis and normality testing
- Confidence interval calculations
- Hypothesis testing (weekend vs weekday, correlation significance)
- Regression diagnostics

### Time Series Analysis
- Seasonal decomposition (additive/multiplicative)
- Trend analysis and change point detection
- Autocorrelation and partial autocorrelation
- Stationarity testing (Augmented Dickey-Fuller)
- Peak and valley identification

### Weather Analysis
- Temperature sensitivity modeling
- Heating and cooling degree day analysis
- Weather threshold identification
- Seasonal correlation analysis
- Weather impact quantification

## 📈 Business Value

### For Utilities
- **Demand Forecasting**: Improve accuracy with weather-based models
- **Peak Management**: Identify opportunities for demand response
- **Infrastructure Planning**: Data-driven capacity planning decisions
- **Operational Efficiency**: Load factor improvement strategies

### For Energy Managers
- **Cost Optimization**: Peak shaving and load management opportunities
- **Performance Monitoring**: KPI tracking and benchmarking
- **Anomaly Detection**: Early identification of operational issues
- **Reporting**: Executive-ready analysis and insights

### For Data Analysts
- **Comprehensive Analysis**: All-in-one platform for load analysis
- **Statistical Rigor**: Proper hypothesis testing and confidence intervals
- **Automated Insights**: AI-powered pattern recognition
- **Exportable Results**: Data and report export capabilities

## 🛠️ Technical Architecture

### Data Processing Pipeline
1. **Data Ingestion**: Automatic format detection and validation
2. **Data Cleaning**: Missing value handling and outlier detection
3. **Feature Engineering**: Time-based and weather derivative features
4. **Data Merging**: Intelligent datetime-based data combination

### Analysis Engine
- **Modular Design**: Separate analysis, visualization, and insight modules
- **Scalable Architecture**: Handles datasets of varying sizes
- **Caching Strategy**: Streamlit caching for performance optimization
- **Error Handling**: Robust error handling and user feedback

### Visualization System
- **Interactive Charts**: Plotly-based professional visualizations
- **Responsive Design**: Mobile-friendly interface
- **Consistent Styling**: Professional theme throughout
- **Export Capability**: Chart and data export functionality

## 📊 Sample Analysis Results

The application provides insights such as:

- "Load shows moderate variability with a coefficient of variation of 18.5%. Peak demand consistently occurs at hour 17, while minimum load is observed at hour 5."
- "There is a strong positive correlation (0.742) between temperature and load, which is statistically significant, indicating meaningful temperature impact on electricity demand."
- "The overall load factor is 67.3%, indicating moderately efficient utilization. There is opportunity for load management improvements."

## 🎯 Performance Features

### Analysis Quality
- **Statistical Rigor**: Proper hypothesis testing and confidence intervals
- **Multiple Methods**: Various analytical approaches for robust results
- **Validation**: Data quality assessment and validation reporting
- **Significance Testing**: All correlations tested for statistical significance

### User Experience
- **Intuitive Interface**: Easy navigation without technical expertise required
- **Progressive Disclosure**: Summary first, details on demand
- **Interactive Analysis**: Drill-down capabilities and filtering
- **Fast Performance**: Optimized for quick analysis and visualization

### Professional Output
- **Executive Reports**: Business-ready summaries and recommendations
- **Technical Documentation**: Detailed methodology and results
- **Export Formats**: CSV, Excel, PDF, and HTML exports
- **High-Quality Charts**: Publication-ready visualizations

## 🔧 Customization

### Adding New Analysis
The modular architecture allows easy extension:
- Add methods to `analyzer.py` for new statistical analysis
- Extend `visualizer.py` for new chart types
- Update `insights.py` for custom business logic

### Configuration Options
Customize analysis through `config.yaml`:
- Adjust statistical thresholds
- Modify visualization themes
- Configure data validation rules
- Set analysis parameters

## 📋 Requirements

### Python Dependencies
- `streamlit>=1.28.0` - Web application framework
- `pandas>=2.0.0` - Data manipulation and analysis
- `plotly>=5.15.0` - Interactive visualizations
- `scipy>=1.11.0` - Statistical analysis
- `scikit-learn>=1.3.0` - Machine learning tools
- `statsmodels>=0.14.0` - Statistical modeling
- `PyYAML>=6.0` - Configuration file handling

See `requirements.txt` for complete dependency list.

## 🚀 Deployment Options

### Local Development
```bash
streamlit run main.py
```

### Production Deployment
- **Streamlit Cloud**: Direct deployment from GitHub
- **Docker**: Containerized deployment
- **AWS/Azure/GCP**: Cloud platform deployment
- **On-Premise**: Internal server deployment

## 📚 Usage Examples

### Basic Workflow
1. Upload load and weather data files
2. Review data validation results
3. Explore executive overview for key insights
4. Dive into detailed time series analysis
5. Analyze weather correlation patterns
6. Export reports and recommendations

### Advanced Analysis
- Use filtering options to focus on specific time periods
- Compare seasonal patterns and trends
- Investigate anomalies and unusual patterns
- Export data for further analysis in other tools

## 🎯 Competitive Advantages

### Technical Excellence
- **Statistical Rigor**: Proper hypothesis testing throughout
- **Performance**: Optimized for large datasets
- **Reliability**: Robust error handling and validation
- **Modularity**: Clean, extensible architecture

### Business Value
- **Actionable Insights**: Clear operational recommendations
- **Executive Focus**: C-suite ready summaries
- **Cost Impact**: Economic implications highlighted
- **Time Savings**: Automated analysis and reporting

### User Experience
- **Professional Interface**: Clean, intuitive design
- **Interactive Analysis**: Drill-down and exploration capabilities
- **Multi-Format Export**: Flexible output options
- **Self-Service**: Minimal training required

## 🔄 Future Enhancements

Planned improvements include:
- Machine learning forecasting models
- Real-time data integration
- Advanced anomaly detection algorithms
- Multi-zone comparative analysis
- API integration capabilities
- Enhanced report customization

## 📞 Support

For questions, issues, or feature requests:
- Review the documentation in this README
- Check the sample data and configuration files
- Examine the code comments and docstrings
- Test with sample data first before using production data

## 📄 License

This project is designed for educational and professional use in energy sector analysis and load forecasting applications.

---

**Built for Excellence** - This analysis platform represents a comprehensive, production-ready solution for electricity load and weather correlation analysis, designed to deliver real business value through advanced analytics and professional presentation.