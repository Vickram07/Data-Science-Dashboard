"""Automatic chart recommendation engine based on data characteristics."""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass


@dataclass
class ChartRecommendation:
    """Represents a chart recommendation."""
    
    chart_type: str
    columns: List[str]
    title: str
    description: str
    priority: int  # 1=highest, 5=lowest
    reason: str
    config: Dict


class ChartRecommender:
    """Analyzes data and recommends appropriate visualizations."""
    
    def __init__(self, df: pd.DataFrame):
        """
        Initialize chart recommender.
        
        Args:
            df: Input dataframe to analyze
        """
        self.df = df
        self.numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
        self.categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        self.datetime_cols = df.select_dtypes(include=['datetime64']).columns.tolist()
        
        # Analyze data characteristics
        self.n_rows = len(df)
        self.n_numeric = len(self.numeric_cols)
        self.n_categorical = len(self.categorical_cols)
        self.n_datetime = len(self.datetime_cols)
    
    def analyze_column(self, col: str) -> Dict:
        """
        Analyze characteristics of a single column.
        
        Args:
            col: Column name
            
        Returns:
            Dictionary with column characteristics
        """
        data = self.df[col]
        
        analysis = {
            'name': col,
            'dtype': str(data.dtype),
            'missing': data.isna().sum(),
            'missing_pct': (data.isna().sum() / len(data)) * 100,
            'unique': data.nunique(),
            'unique_pct': (data.nunique() / len(data)) * 100
        }
        
        if col in self.numeric_cols:
            analysis.update({
                'min': data.min(),
                'max': data.max(),
                'mean': data.mean(),
                'median': data.median(),
                'std': data.std(),
                'skewness': data.skew(),
                'has_outliers': self._has_outliers(data)
            })
        
        elif col in self.categorical_cols:
            value_counts = data.value_counts()
            analysis.update({
                'top_value': value_counts.index[0] if len(value_counts) > 0 else None,
                'top_count': value_counts.iloc[0] if len(value_counts) > 0 else 0,
                'is_binary': data.nunique() == 2,
                'is_low_cardinality': data.nunique() <= 10,
                'is_high_cardinality': data.nunique() > 50
            })
        
        return analysis
    
    def _has_outliers(self, data: pd.Series) -> bool:
        """Check if numeric data has outliers using IQR method."""
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        return ((data < lower_bound) | (data > upper_bound)).any()
    
    def recommend_charts(self, max_recommendations: int = 10) -> List[ChartRecommendation]:
        """
        Generate chart recommendations based on data analysis.
        
        Args:
            max_recommendations: Maximum number of recommendations
            
        Returns:
            List of chart recommendations sorted by priority
        """
        recommendations = []
        
        # 1. Distribution analysis for numeric columns
        if self.n_numeric >= 1:
            recommendations.extend(self._recommend_distributions())
        
        # 2. Relationship analysis for numeric columns
        if self.n_numeric >= 2:
            recommendations.extend(self._recommend_relationships())
        
        # 3. Categorical analysis
        if self.n_categorical >= 1:
            recommendations.extend(self._recommend_categorical())
        
        # 4. Mixed analysis (numeric + categorical)
        if self.n_numeric >= 1 and self.n_categorical >= 1:
            recommendations.extend(self._recommend_mixed())
        
        # 5. Time series analysis
        if self.n_datetime >= 1 and self.n_numeric >= 1:
            recommendations.extend(self._recommend_timeseries())
        
        # 6. Correlation analysis
        if self.n_numeric >= 2:
            recommendations.extend(self._recommend_correlation())
        
        # Sort by priority and limit
        recommendations.sort(key=lambda x: x.priority)
        return recommendations[:max_recommendations]
    
    def _recommend_distributions(self) -> List[ChartRecommendation]:
        """Recommend distribution charts for numeric columns."""
        recommendations = []
        
        for col in self.numeric_cols[:3]:  # Top 3 numeric columns
            analysis = self.analyze_column(col)
            
            # Histogram
            recommendations.append(ChartRecommendation(
                chart_type='histogram',
                columns=[col],
                title=f"Distribution of {col}",
                description=f"Shows the frequency distribution of {col}",
                priority=1 if col == self.numeric_cols[0] else 2,
                reason=f"Numeric column with {analysis['unique']} unique values",
                config={'column': col, 'bins': 30}
            ))
            
            # Boxplot (especially if outliers detected)
            if analysis.get('has_outliers', False):
                recommendations.append(ChartRecommendation(
                    chart_type='boxplot',
                    columns=[col],
                    title=f"Boxplot of {col} (Outliers Detected)",
                    description=f"Identifies outliers and quartiles in {col}",
                    priority=1,
                    reason=f"Outliers detected in {col}",
                    config={'column': col}
                ))
        
        return recommendations
    
    def _recommend_relationships(self) -> List[ChartRecommendation]:
        """Recommend relationship charts for numeric columns."""
        recommendations = []
        
        # Calculate correlations
        corr_matrix = self.df[self.numeric_cols].corr()
        
        # Find top correlated pairs
        correlations = []
        for i in range(len(self.numeric_cols)):
            for j in range(i + 1, len(self.numeric_cols)):
                col1 = self.numeric_cols[i]
                col2 = self.numeric_cols[j]
                corr_value = corr_matrix.loc[col1, col2]
                if not np.isnan(corr_value):
                    correlations.append((col1, col2, abs(corr_value), corr_value))
        
        # Sort by absolute correlation
        correlations.sort(key=lambda x: x[2], reverse=True)
        
        # Recommend scatter plots for top correlations
        for col1, col2, abs_corr, corr in correlations[:3]:
            if abs_corr > 0.3:  # Only recommend if moderate correlation
                recommendations.append(ChartRecommendation(
                    chart_type='scatter',
                    columns=[col1, col2],
                    title=f"{col2} vs {col1}",
                    description=f"Relationship between {col1} and {col2} (correlation: {corr:.2f})",
                    priority=1 if abs_corr > 0.7 else 2,
                    reason=f"Strong correlation detected ({corr:.2f})",
                    config={'x': col1, 'y': col2}
                ))
        
        return recommendations
    
    def _recommend_categorical(self) -> List[ChartRecommendation]:
        """Recommend charts for categorical columns."""
        recommendations = []
        
        for col in self.categorical_cols[:2]:  # Top 2 categorical columns
            analysis = self.analyze_column(col)
            
            if analysis['is_low_cardinality']:
                # Bar chart for low cardinality
                recommendations.append(ChartRecommendation(
                    chart_type='bar',
                    columns=[col],
                    title=f"Count by {col}",
                    description=f"Shows frequency of each category in {col}",
                    priority=2,
                    reason=f"Categorical column with {analysis['unique']} categories",
                    config={'x': col, 'y': 'count'}
                ))
        
        return recommendations
    
    def _recommend_mixed(self) -> List[ChartRecommendation]:
        """Recommend charts for numeric + categorical combinations."""
        recommendations = []
        
        # Numeric by categorical
        for num_col in self.numeric_cols[:2]:
            for cat_col in self.categorical_cols[:2]:
                cat_analysis = self.analyze_column(cat_col)
                
                if cat_analysis['is_low_cardinality']:
                    # Grouped boxplot
                    recommendations.append(ChartRecommendation(
                        chart_type='boxplot',
                        columns=[num_col, cat_col],
                        title=f"{num_col} by {cat_col}",
                        description=f"Compare {num_col} across {cat_col} categories",
                        priority=2,
                        reason=f"Compare numeric values across categories",
                        config={'column': num_col, 'group_by': cat_col}
                    ))
                    
                    # Bar chart (aggregated)
                    recommendations.append(ChartRecommendation(
                        chart_type='bar',
                        columns=[cat_col, num_col],
                        title=f"Average {num_col} by {cat_col}",
                        description=f"Shows mean {num_col} for each {cat_col}",
                        priority=3,
                        reason=f"Aggregate numeric by category",
                        config={'x': cat_col, 'y': num_col, 'agg': 'mean'}
                    ))
        
        return recommendations
    
    def _recommend_timeseries(self) -> List[ChartRecommendation]:
        """Recommend time series charts."""
        recommendations = []
        
        for date_col in self.datetime_cols[:1]:
            for num_col in self.numeric_cols[:2]:
                recommendations.append(ChartRecommendation(
                    chart_type='line',
                    columns=[date_col, num_col],
                    title=f"{num_col} over Time",
                    description=f"Shows trend of {num_col} over {date_col}",
                    priority=1,
                    reason=f"Time series data detected",
                    config={'x': date_col, 'y': num_col}
                ))
        
        return recommendations
    
    def _recommend_correlation(self) -> List[ChartRecommendation]:
        """Recommend correlation heatmap."""
        recommendations = []
        
        if self.n_numeric >= 2:
            recommendations.append(ChartRecommendation(
                chart_type='correlation',
                columns=self.numeric_cols,
                title="Correlation Heatmap",
                description=f"Shows correlations between all {self.n_numeric} numeric variables",
                priority=2,
                reason=f"Multiple numeric columns ({self.n_numeric}) available",
                config={'columns': self.numeric_cols}
            ))
        
        return recommendations
    
    def get_data_summary(self) -> Dict:
        """
        Get summary of data characteristics.
        
        Returns:
            Dictionary with data summary
        """
        return {
            'total_rows': self.n_rows,
            'total_columns': len(self.df.columns),
            'numeric_columns': self.n_numeric,
            'categorical_columns': self.n_categorical,
            'datetime_columns': self.n_datetime,
            'missing_values': self.df.isna().sum().sum(),
            'missing_pct': (self.df.isna().sum().sum() / (self.n_rows * len(self.df.columns))) * 100,
            'memory_usage': f"{self.df.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB"
        }
    
    def explain_recommendation(self, recommendation: ChartRecommendation) -> str:
        """
        Generate detailed explanation for a recommendation.
        
        Args:
            recommendation: Chart recommendation
            
        Returns:
            Detailed explanation string
        """
        cols = recommendation.columns
        
        if recommendation.chart_type == 'histogram':
            return f"A histogram is ideal for understanding the distribution of {cols[0]}. " \
                   f"It shows how values are spread and helps identify patterns like skewness or multiple peaks."
        
        elif recommendation.chart_type == 'boxplot':
            return f"A boxplot reveals the quartiles and outliers in {cols[0]}. " \
                   f"It's perfect for identifying unusual values and understanding data spread."
        
        elif recommendation.chart_type == 'scatter' and len(cols) >= 2:
            return f"A scatter plot shows the relationship between {cols[0]} and {cols[1]}. " \
                   f"It helps identify correlations, trends, and clusters in your data."
        
        elif recommendation.chart_type == 'bar':
            return f"A bar chart compares values across categories. " \
                   f"It's great for seeing which categories have the highest or lowest values."
        
        elif recommendation.chart_type == 'line' and len(cols) >= 2:
            return f"A line chart displays trends over time. " \
                   f"It's perfect for identifying patterns, seasonality, and changes in {cols[1]}."
        
        elif recommendation.chart_type == 'correlation':
            return f"A correlation heatmap shows relationships between all numeric variables at once. " \
                   f"It helps identify which variables are related and might influence each other."
        
        else:
            return recommendation.description


def get_chart_icon(chart_type: str) -> str:
    """Get emoji icon for chart type."""
    icons = {
        'histogram': '📊',
        'boxplot': '📦',
        'scatter': '🔵',
        'bar': '📊',
        'line': '📈',
        'correlation': '🔥'
    }
    return icons.get(chart_type, '📈')
