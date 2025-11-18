"""Data Quality Assessment and Visualization Module."""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor


class DataQualityAssessor:
    """Comprehensive data quality assessment engine."""
    
    def __init__(self, df: pd.DataFrame):
        """Initialize with dataframe."""
        self.df = df
        self.quality_report = {}
        
    def calculate_overall_score(self) -> dict:
        """Calculate overall data quality score (0-100)."""
        scores = {
            'completeness': self._completeness_score(),
            'uniqueness': self._uniqueness_score(),
            'consistency': self._consistency_score(),
            'validity': self._validity_score()
        }
        
        # Weighted average
        overall = (
            scores['completeness'] * 0.35 +
            scores['uniqueness'] * 0.25 +
            scores['consistency'] * 0.25 +
            scores['validity'] * 0.15
        )
        
        # Determine quality level
        if overall >= 90:
            level = "Excellent"
            color = "green"
        elif overall >= 75:
            level = "Good"
            color = "lightgreen"
        elif overall >= 60:
            level = "Fair"
            color = "orange"
        else:
            level = "Poor"
            color = "red"
        
        return {
            'overall': overall,
            'level': level,
            'color': color,
            'scores': scores
        }
    
    def _completeness_score(self) -> float:
        """Calculate completeness score based on missing values."""
        total_cells = self.df.shape[0] * self.df.shape[1]
        missing_cells = self.df.isnull().sum().sum()
        return ((total_cells - missing_cells) / total_cells) * 100
    
    def _uniqueness_score(self) -> float:
        """Calculate uniqueness score based on duplicates."""
        total_rows = len(self.df)
        duplicate_rows = self.df.duplicated().sum()
        return ((total_rows - duplicate_rows) / total_rows) * 100
    
    def _consistency_score(self) -> float:
        """Calculate consistency score based on data types."""
        consistent_cols = 0
        total_cols = len(self.df.columns)
        
        for col in self.df.columns:
            # Check if column has consistent data type
            if self.df[col].dtype in [np.int64, np.float64, np.bool_]:
                consistent_cols += 1
            elif self.df[col].dtype == 'object':
                # Check if it's consistently string
                non_null = self.df[col].dropna()
                if len(non_null) > 0 and all(isinstance(x, str) for x in non_null):
                    consistent_cols += 1
        
        return (consistent_cols / total_cols) * 100 if total_cols > 0 else 100
    
    def _validity_score(self) -> float:
        """Calculate validity score based on outliers."""
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            return 100
        
        total_values = 0
        valid_values = 0
        
        for col in numeric_cols:
            col_data = self.df[col].dropna()
            if len(col_data) > 0:
                # Use IQR method for outlier detection
                Q1 = col_data.quantile(0.25)
                Q3 = col_data.quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outliers = ((col_data < lower_bound) | (col_data > upper_bound)).sum()
                total_values += len(col_data)
                valid_values += (len(col_data) - outliers)
        
        return (valid_values / total_values) * 100 if total_values > 0 else 100
    
    def detect_missing_patterns(self) -> dict:
        """Detect missing value patterns (MCAR, MAR, MNAR)."""
        missing_counts = self.df.isnull().sum()
        missing_cols = missing_counts[missing_counts > 0]
        
        if len(missing_cols) == 0:
            return {
                'pattern': 'No Missing Values',
                'missing_percentage': 0.0,
                'affected_columns': 0,
                'description': 'Dataset is complete',
                'recommendation': 'No action needed'
            }
        
        # Calculate missing percentage
        missing_pct = (missing_counts.sum() / (self.df.shape[0] * self.df.shape[1])) * 100
        
        # Simple heuristic for pattern detection
        if missing_pct < 5:
            pattern = 'MCAR (Missing Completely At Random)'
            recommendation = 'Safe to use simple imputation or deletion'
        elif missing_pct < 20:
            pattern = 'MAR (Missing At Random)'
            recommendation = 'Use advanced imputation methods (KNN, MICE)'
        else:
            pattern = 'MNAR (Missing Not At Random)'
            recommendation = 'Investigate missingness mechanism, consider domain knowledge'
        
        return {
            'pattern': pattern,
            'missing_percentage': missing_pct,
            'affected_columns': len(missing_cols),
            'description': f'{missing_pct:.1f}% of data is missing across {len(missing_cols)} columns',
            'recommendation': recommendation
        }
    
    def detect_duplicates(self) -> dict:
        """Identify duplicate rows."""
        duplicates = self.df.duplicated()
        duplicate_count = duplicates.sum()
        
        if duplicate_count == 0:
            return {
                'count': 0,
                'percentage': 0.0,
                'indices': [],
                'recommendation': 'No duplicates found'
            }
        
        duplicate_indices = self.df[duplicates].index.tolist()
        duplicate_pct = (duplicate_count / len(self.df)) * 100
        
        return {
            'count': int(duplicate_count),
            'percentage': duplicate_pct,
            'indices': duplicate_indices[:100],  # First 100
            'recommendation': f'Remove {duplicate_count} duplicate rows to improve data quality'
        }
    
    def detect_outliers(self, method='iqr') -> dict:
        """Detect outliers using multiple methods."""
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) == 0:
            return {'method': method, 'outliers': {}, 'total_outliers': 0, 'affected_columns': 0}
        
        outliers_by_column = {}
        
        for col in numeric_cols:
            col_data = self.df[col].dropna()
            if len(col_data) == 0:
                continue
            
            if method == 'iqr':
                Q1 = col_data.quantile(0.25)
                Q3 = col_data.quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                outlier_mask = (self.df[col] < lower_bound) | (self.df[col] > upper_bound)
                
            elif method == 'zscore':
                z_scores = np.abs(stats.zscore(col_data))
                outlier_mask = pd.Series(False, index=self.df.index)
                outlier_mask[col_data.index] = z_scores > 3
                
            elif method == 'isolation_forest':
                if len(col_data) >= 10:
                    iso_forest = IsolationForest(contamination=0.1, random_state=42)
                    predictions = iso_forest.fit_predict(col_data.values.reshape(-1, 1))
                    outlier_mask = pd.Series(False, index=self.df.index)
                    outlier_mask[col_data.index] = predictions == -1
                else:
                    outlier_mask = pd.Series(False, index=self.df.index)
            
            elif method == 'lof':
                if len(col_data) >= 20:
                    lof = LocalOutlierFactor(n_neighbors=min(20, len(col_data)-1))
                    predictions = lof.fit_predict(col_data.values.reshape(-1, 1))
                    outlier_mask = pd.Series(False, index=self.df.index)
                    outlier_mask[col_data.index] = predictions == -1
                else:
                    outlier_mask = pd.Series(False, index=self.df.index)
            
            outlier_count = outlier_mask.sum()
            if outlier_count > 0:
                outliers_by_column[col] = {
                    'count': int(outlier_count),
                    'percentage': (outlier_count / len(self.df)) * 100,
                    'indices': self.df[outlier_mask].index.tolist()[:50]  # First 50
                }
        
        total_outliers = sum(info['count'] for info in outliers_by_column.values())
        
        return {
            'method': method,
            'outliers': outliers_by_column,
            'total_outliers': total_outliers,
            'affected_columns': len(outliers_by_column)
        }
    
    def check_data_types(self) -> dict:
        """Check data type consistency."""
        type_issues = []
        
        for col in self.df.columns:
            col_data = self.df[col].dropna()
            if len(col_data) == 0:
                continue
            
            # Check for mixed types in object columns
            if self.df[col].dtype == 'object':
                types = col_data.apply(type).unique()
                if len(types) > 1:
                    type_issues.append({
                        'column': col,
                        'issue': 'Mixed types',
                        'types': [str(t) for t in types],
                        'recommendation': 'Convert to consistent type or split column'
                    })
            
            # Check for numeric columns stored as strings
            if self.df[col].dtype == 'object':
                try:
                    pd.to_numeric(col_data, errors='raise')
                    type_issues.append({
                        'column': col,
                        'issue': 'Numeric data stored as string',
                        'recommendation': 'Convert to numeric type'
                    })
                except:
                    pass
        
        return {
            'issues': type_issues,
            'count': len(type_issues),
            'recommendation': 'Fix type inconsistencies before analysis' if type_issues else 'All types are consistent'
        }
    
    def generate_full_report(self) -> dict:
        """Generate comprehensive quality report."""
        return {
            'overall_score': self.calculate_overall_score(),
            'missing_patterns': self.detect_missing_patterns(),
            'duplicates': self.detect_duplicates(),
            'outliers_iqr': self.detect_outliers('iqr'),
            'outliers_zscore': self.detect_outliers('zscore'),
            'type_consistency': self.check_data_types(),
            'dataset_info': {
                'rows': len(self.df),
                'columns': len(self.df.columns),
                'numeric_columns': len(self.df.select_dtypes(include=[np.number]).columns),
                'categorical_columns': len(self.df.select_dtypes(include=['object', 'category']).columns),
                'memory_mb': self.df.memory_usage(deep=True).sum() / 1024**2
            }
        }


def create_missing_values_heatmap(df: pd.DataFrame) -> go.Figure:
    """Create missingno-style heatmap for missing values."""
    # Calculate missing values
    missing_matrix = df.isnull().astype(int)
    
    if missing_matrix.sum().sum() == 0:
        # No missing values
        fig = go.Figure()
        fig.add_annotation(
            text="No Missing Values Found! 🎉",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=20, color="green")
        )
        fig.update_layout(
            title="Missing Values Heatmap",
            height=400
        )
        return fig
    
    # Create heatmap
    fig = go.Figure(data=go.Heatmap(
        z=missing_matrix.T.values,
        x=missing_matrix.index,
        y=missing_matrix.columns,
        colorscale=[[0, 'lightgray'], [1, 'darkred']],
        showscale=False,
        hovertemplate='Row: %{x}<br>Column: %{y}<br>Missing: %{z}<extra></extra>'
    ))
    
    fig.update_layout(
        title="Missing Values Heatmap (Red = Missing)",
        xaxis_title="Row Index",
        yaxis_title="Columns",
        height=max(400, len(df.columns) * 20),
        xaxis=dict(showticklabels=False)
    )
    
    return fig


def create_quality_gauge_chart(score: float, title: str) -> go.Figure:
    """Create gauge chart for quality score."""
    # Determine color based on score
    if score >= 90:
        color = "green"
    elif score >= 75:
        color = "lightgreen"
    elif score >= 60:
        color = "orange"
    else:
        color = "red"
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=score,
        title={'text': title},
        delta={'reference': 80},
        gauge={
            'axis': {'range': [None, 100]},
            'bar': {'color': color},
            'steps': [
                {'range': [0, 60], 'color': "lightgray"},
                {'range': [60, 75], 'color': "lightyellow"},
                {'range': [75, 90], 'color': "lightgreen"},
                {'range': [90, 100], 'color': "green"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 80
            }
        }
    ))
    
    fig.update_layout(height=300)
    return fig


def create_outlier_boxplot(df: pd.DataFrame, column: str) -> go.Figure:
    """Create boxplot showing outliers."""
    fig = go.Figure()
    
    fig.add_trace(go.Box(
        y=df[column],
        name=column,
        boxmean='sd',
        marker_color='lightblue',
        marker=dict(
            outliercolor='red',
            size=8
        )
    ))
    
    fig.update_layout(
        title=f"Outlier Detection: {column}",
        yaxis_title=column,
        showlegend=False,
        height=400
    )
    
    return fig
