"""AI-Powered Insights Engine - Smart data analysis and recommendations."""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from sklearn.ensemble import IsolationForest
from scipy import stats


class AIInsightsEngine:
    """Generate AI-powered insights from data."""
    
    def __init__(self):
        self.insights = []
    
    def generate_data_summary(self, df: pd.DataFrame) -> str:
        """Generate natural language data description."""
        n_rows, n_cols = df.shape
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        
        summary = f"The dataset contains {n_rows:,} rows and {n_cols} columns. "
        summary += f"There are {len(numeric_cols)} numeric features and {len(categorical_cols)} categorical features. "
        
        # Missing values
        missing_pct = (df.isnull().sum().sum() / (n_rows * n_cols)) * 100
        if missing_pct > 10:
            summary += f"⚠️ {missing_pct:.1f}% of values are missing. "
        elif missing_pct > 0:
            summary += f"The data has {missing_pct:.1f}% missing values. "
        else:
            summary += "The data is complete with no missing values. "
        
        return summary
    
    def detect_anomalies(self, df: pd.DataFrame, contamination: float = 0.1) -> Dict:
        """Detect anomalies using Isolation Forest."""
        numeric_df = df.select_dtypes(include=[np.number]).dropna()
        
        if len(numeric_df) < 10:
            return {'anomalies': [], 'explanation': 'Insufficient data for anomaly detection'}
        
        iso_forest = IsolationForest(contamination=contamination, random_state=42)
        predictions = iso_forest.fit_predict(numeric_df)
        
        anomaly_indices = np.where(predictions == -1)[0]
        
        explanation = f"Detected {len(anomaly_indices)} anomalies ({len(anomaly_indices)/len(numeric_df)*100:.1f}% of data). "
        explanation += "These are data points that significantly deviate from the normal pattern."
        
        return {
            'anomalies': anomaly_indices.tolist(),
            'n_anomalies': len(anomaly_indices),
            'explanation': explanation
        }
    
    def identify_correlations(self, df: pd.DataFrame, threshold: float = 0.7) -> List[Dict]:
        """Identify strong correlations automatically."""
        numeric_df = df.select_dtypes(include=[np.number])
        
        if len(numeric_df.columns) < 2:
            return []
        
        corr_matrix = numeric_df.corr()
        strong_corrs = []
        
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_val = corr_matrix.iloc[i, j]
                if abs(corr_val) >= threshold:
                    strong_corrs.append({
                        'feature1': corr_matrix.columns[i],
                        'feature2': corr_matrix.columns[j],
                        'correlation': float(corr_val),
                        'strength': 'strong positive' if corr_val > 0 else 'strong negative'
                    })
        
        return strong_corrs
    
    def recommend_cleaning_steps(self, df: pd.DataFrame) -> List[str]:
        """Recommend data cleaning steps."""
        recommendations = []
        
        # Check missing values
        missing = df.isnull().sum()
        if missing.sum() > 0:
            high_missing = missing[missing > len(df) * 0.5]
            if len(high_missing) > 0:
                recommendations.append(f"Consider removing columns with >50% missing: {', '.join(high_missing.index.tolist())}")
            else:
                recommendations.append("Impute missing values using mean/median for numeric or mode for categorical")
        
        # Check duplicates
        n_duplicates = df.duplicated().sum()
        if n_duplicates > 0:
            recommendations.append(f"Remove {n_duplicates} duplicate rows")
        
        # Check data types
        for col in df.columns:
            if df[col].dtype == 'object':
                try:
                    pd.to_numeric(df[col])
                    recommendations.append(f"Convert '{col}' to numeric type")
                except:
                    pass
        
        if not recommendations:
            recommendations.append("✅ Data looks clean! No major issues detected.")
        
        return recommendations
    
    def recommend_models(self, df: pd.DataFrame, target_col: str) -> List[str]:
        """Recommend suitable ML models."""
        recommendations = []
        
        n_samples = len(df)
        target = df[target_col]
        
        # Determine task type
        if target.dtype in [np.float64, np.float32, np.int64, np.int32]:
            if target.nunique() < 10:
                task = 'classification'
            else:
                task = 'regression'
        else:
            task = 'classification'
        
        # Recommend based on data size and task
        if task == 'regression':
            if n_samples < 1000:
                recommendations = ['Linear Regression', 'Ridge Regression', 'Random Forest']
            else:
                recommendations = ['XGBoost', 'LightGBM', 'Random Forest']
        else:
            if n_samples < 1000:
                recommendations = ['Logistic Regression', 'Random Forest', 'SVM']
            else:
                recommendations = ['XGBoost', 'LightGBM', 'Random Forest']
        
        return recommendations
    
    def generate_insights(self, df: pd.DataFrame) -> List[str]:
        """Generate comprehensive insights."""
        insights = []
        
        # Data summary insight
        insights.append(self.generate_data_summary(df))
        
        # Correlation insights
        corrs = self.identify_correlations(df)
        if corrs:
            top_corr = corrs[0]
            insights.append(
                f"📊 Strong correlation detected: {top_corr['feature1']} and {top_corr['feature2']} "
                f"have a {top_corr['strength']} relationship (r={top_corr['correlation']:.2f})"
            )
        
        # Anomaly insights
        anomalies = self.detect_anomalies(df)
        if anomalies['n_anomalies'] > 0:
            insights.append(f"⚠️ {anomalies['explanation']}")
        
        # Data quality insight
        cleaning_steps = self.recommend_cleaning_steps(df)
        if len(cleaning_steps) > 1:
            insights.append(f"🔧 Data quality: {cleaning_steps[0]}")
        
        return insights
