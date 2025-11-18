"""Smart Data Profiling - Automatic type detection and quality scoring."""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple


class SmartDataProfiler:
    """Smart data profiling with automatic type detection and quality scoring."""
    
    def __init__(self):
        self.profile = {}
    
    def detect_column_types(self, df: pd.DataFrame) -> Dict:
        """Detect and suggest column types."""
        type_suggestions = {}
        
        for col in df.columns:
            current_type = str(df[col].dtype)
            suggested_type = current_type
            confidence = 1.0
            
            # Try to detect better types
            if df[col].dtype == 'object':
                # Check if it's actually numeric
                try:
                    pd.to_numeric(df[col])
                    suggested_type = 'numeric'
                    confidence = 0.9
                except:
                    # Check if it's datetime
                    try:
                        pd.to_datetime(df[col])
                        suggested_type = 'datetime'
                        confidence = 0.8
                    except:
                        # Check if it's categorical
                        if df[col].nunique() / len(df) < 0.05:
                            suggested_type = 'categorical'
                            confidence = 0.9
                        else:
                            suggested_type = 'text'
            
            type_suggestions[col] = {
                'current': current_type,
                'suggested': suggested_type,
                'confidence': confidence,
                'needs_conversion': current_type != suggested_type
            }
        
        return type_suggestions
    
    def calculate_quality_score(self, df: pd.DataFrame) -> Dict:
        """Calculate overall data quality score."""
        scores = {}
        
        # Completeness score (0-100)
        completeness = (1 - df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100
        scores['completeness'] = float(completeness)
        
        # Uniqueness score (check for duplicates)
        uniqueness = (1 - df.duplicated().sum() / len(df)) * 100
        scores['uniqueness'] = float(uniqueness)
        
        # Consistency score (check data types)
        type_issues = 0
        for col in df.columns:
            if df[col].dtype == 'object':
                # Check if values are consistent
                if df[col].apply(type).nunique() > 1:
                    type_issues += 1
        
        consistency = (1 - type_issues / len(df.columns)) * 100
        scores['consistency'] = float(consistency)
        
        # Overall score (weighted average)
        overall = (completeness * 0.4 + uniqueness * 0.3 + consistency * 0.3)
        scores['overall'] = float(overall)
        
        # Quality level
        if overall >= 90:
            scores['level'] = 'Excellent'
        elif overall >= 75:
            scores['level'] = 'Good'
        elif overall >= 60:
            scores['level'] = 'Fair'
        else:
            scores['level'] = 'Poor'
        
        return scores
    
    def score_column_quality(self, df: pd.DataFrame) -> Dict:
        """Score quality of individual columns."""
        column_scores = {}
        
        for col in df.columns:
            score = 100.0
            issues = []
            
            # Missing values penalty
            missing_pct = (df[col].isnull().sum() / len(df)) * 100
            if missing_pct > 0:
                score -= min(missing_pct, 30)
                issues.append(f"{missing_pct:.1f}% missing")
            
            # Duplicate values (for supposedly unique columns)
            if df[col].nunique() < len(df) * 0.5:
                dup_pct = (1 - df[col].nunique() / len(df)) * 100
                if dup_pct > 50:
                    score -= 10
                    issues.append(f"{dup_pct:.1f}% duplicates")
            
            # Outliers (for numeric columns)
            if df[col].dtype in [np.float64, np.int64]:
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                outliers = ((df[col] < (Q1 - 1.5 * IQR)) | (df[col] > (Q3 + 1.5 * IQR))).sum()
                outlier_pct = (outliers / len(df)) * 100
                if outlier_pct > 5:
                    score -= min(outlier_pct, 15)
                    issues.append(f"{outlier_pct:.1f}% outliers")
            
            column_scores[col] = {
                'score': max(0, score),
                'issues': issues,
                'level': 'Good' if score >= 80 else 'Fair' if score >= 60 else 'Poor'
            }
        
        return column_scores
    
    def analyze_missing_patterns(self, df: pd.DataFrame) -> Dict:
        """Analyze missing data patterns."""
        missing_analysis = {}
        
        total_missing = df.isnull().sum().sum()
        if total_missing == 0:
            return {'pattern': 'No missing data', 'recommendation': 'No action needed'}
        
        # Calculate missing percentage per column
        missing_per_col = df.isnull().sum() / len(df) * 100
        high_missing = missing_per_col[missing_per_col > 50].index.tolist()
        
        # Determine pattern
        if len(high_missing) > 0:
            pattern = 'MNAR (Missing Not At Random)'
            recommendation = f"Consider removing columns: {', '.join(high_missing)}"
        elif missing_per_col.max() < 5:
            pattern = 'MCAR (Missing Completely At Random)'
            recommendation = "Safe to use simple imputation (mean/median/mode)"
        else:
            pattern = 'MAR (Missing At Random)'
            recommendation = "Use advanced imputation (KNN, iterative)"
        
        missing_analysis = {
            'pattern': pattern,
            'total_missing': int(total_missing),
            'missing_percentage': float(total_missing / (len(df) * len(df.columns)) * 100),
            'columns_affected': missing_per_col[missing_per_col > 0].to_dict(),
            'recommendation': recommendation
        }
        
        return missing_analysis
    
    def create_feature_relationship_map(self, df: pd.DataFrame) -> Dict:
        """Build feature dependency graph."""
        numeric_df = df.select_dtypes(include=[np.number])
        
        if len(numeric_df.columns) < 2:
            return {'relationships': [], 'redundant_features': []}
        
        corr_matrix = numeric_df.corr().abs()
        
        # Find highly correlated pairs (potential redundancy)
        redundant = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                if corr_matrix.iloc[i, j] > 0.95:
                    redundant.append({
                        'feature1': corr_matrix.columns[i],
                        'feature2': corr_matrix.columns[j],
                        'correlation': float(corr_matrix.iloc[i, j])
                    })
        
        # Suggest feature combinations
        combinations = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_val = corr_matrix.iloc[i, j]
                if 0.3 < corr_val < 0.7:
                    combinations.append({
                        'feature1': corr_matrix.columns[i],
                        'feature2': corr_matrix.columns[j],
                        'suggestion': 'interaction_term'
                    })
        
        return {
            'redundant_features': redundant,
            'suggested_combinations': combinations[:5]  # Top 5
        }
    
    def generate_profile_report(self, df: pd.DataFrame) -> Dict:
        """Generate comprehensive data profile."""
        return {
            'type_detection': self.detect_column_types(df),
            'quality_score': self.calculate_quality_score(df),
            'column_scores': self.score_column_quality(df),
            'missing_analysis': self.analyze_missing_patterns(df),
            'feature_relationships': self.create_feature_relationship_map(df)
        }
