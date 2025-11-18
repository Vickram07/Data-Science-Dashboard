"""Automated Feature Engineering - Create and select features."""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple
from sklearn.preprocessing import (
    PolynomialFeatures, StandardScaler, MinMaxScaler,
    LabelEncoder, OneHotEncoder
)
from sklearn.feature_selection import (
    SelectKBest, f_regression, f_classif, mutual_info_regression,
    mutual_info_classif, RFE
)
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier


class FeatureEngineer:
    """Automated feature engineering and selection."""
    
    def __init__(self):
        self.transformers = {}
        self.selected_features = None
    
    def create_polynomial_features(
        self,
        df: pd.DataFrame,
        columns: List[str],
        degree: int = 2,
        include_bias: bool = False
    ) -> pd.DataFrame:
        """
        Create polynomial features.
        
        Args:
            df: Input dataframe
            columns: Columns to create polynomial features from
            degree: Polynomial degree
            include_bias: Whether to include bias column
            
        Returns:
            DataFrame with polynomial features
        """
        poly = PolynomialFeatures(degree=degree, include_bias=include_bias)
        
        X_poly = poly.fit_transform(df[columns])
        
        # Create feature names
        feature_names = poly.get_feature_names_out(columns)
        
        # Create new dataframe
        df_poly = pd.DataFrame(X_poly, columns=feature_names, index=df.index)
        
        # Combine with original
        df_result = pd.concat([df.drop(columns=columns), df_poly], axis=1)
        
        self.transformers['polynomial'] = poly
        
        return df_result
    
    def create_interaction_features(
        self,
        df: pd.DataFrame,
        columns: List[str]
    ) -> pd.DataFrame:
        """
        Create interaction features (pairwise products).
        
        Args:
            df: Input dataframe
            columns: Columns to create interactions from
            
        Returns:
            DataFrame with interaction features
        """
        df_result = df.copy()
        
        for i, col1 in enumerate(columns):
            for col2 in columns[i+1:]:
                interaction_name = f"{col1}_x_{col2}"
                df_result[interaction_name] = df[col1] * df[col2]
        
        return df_result
    
    def create_mathematical_transforms(
        self,
        df: pd.DataFrame,
        columns: List[str],
        transforms: List[str] = ['log', 'sqrt', 'square']
    ) -> pd.DataFrame:
        """
        Create mathematical transformations.
        
        Args:
            df: Input dataframe
            columns: Columns to transform
            transforms: List of transforms ('log', 'sqrt', 'square', 'reciprocal')
            
        Returns:
            DataFrame with transformed features
        """
        df_result = df.copy()
        
        for col in columns:
            if 'log' in transforms:
                # Add small constant to avoid log(0)
                df_result[f"{col}_log"] = np.log1p(np.abs(df[col]))
            
            if 'sqrt' in transforms:
                df_result[f"{col}_sqrt"] = np.sqrt(np.abs(df[col]))
            
            if 'square' in transforms:
                df_result[f"{col}_square"] = df[col] ** 2
            
            if 'reciprocal' in transforms:
                # Avoid division by zero
                df_result[f"{col}_reciprocal"] = 1 / (df[col] + 1e-10)
        
        return df_result
    
    def extract_datetime_features(
        self,
        df: pd.DataFrame,
        datetime_columns: List[str]
    ) -> pd.DataFrame:
        """
        Extract features from datetime columns.
        
        Args:
            df: Input dataframe
            datetime_columns: Datetime column names
            
        Returns:
            DataFrame with datetime features
        """
        df_result = df.copy()
        
        for col in datetime_columns:
            # Convert to datetime if not already
            if not pd.api.types.is_datetime64_any_dtype(df[col]):
                df_result[col] = pd.to_datetime(df[col], errors='coerce')
            
            # Extract features
            df_result[f"{col}_year"] = df_result[col].dt.year
            df_result[f"{col}_month"] = df_result[col].dt.month
            df_result[f"{col}_day"] = df_result[col].dt.day
            df_result[f"{col}_dayofweek"] = df_result[col].dt.dayofweek
            df_result[f"{col}_quarter"] = df_result[col].dt.quarter
            df_result[f"{col}_is_weekend"] = (df_result[col].dt.dayofweek >= 5).astype(int)
            df_result[f"{col}_is_month_start"] = df_result[col].dt.is_month_start.astype(int)
            df_result[f"{col}_is_month_end"] = df_result[col].dt.is_month_end.astype(int)
            
            # Drop original datetime column
            df_result = df_result.drop(columns=[col])
        
        return df_result
    
    def encode_categorical_features(
        self,
        df: pd.DataFrame,
        categorical_columns: List[str],
        method: str = 'onehot',
        max_categories: int = 10
    ) -> pd.DataFrame:
        """
        Encode categorical features.
        
        Args:
            df: Input dataframe
            categorical_columns: Categorical column names
            method: 'onehot', 'label', 'frequency', or 'target'
            max_categories: Maximum categories for one-hot encoding
            
        Returns:
            DataFrame with encoded features
        """
        df_result = df.copy()
        
        for col in categorical_columns:
            n_categories = df[col].nunique()
            
            if method == 'onehot' and n_categories <= max_categories:
                # One-hot encoding
                dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
                df_result = pd.concat([df_result.drop(columns=[col]), dummies], axis=1)
            
            elif method == 'label':
                # Label encoding
                le = LabelEncoder()
                df_result[col] = le.fit_transform(df[col].astype(str))
                self.transformers[f'label_encoder_{col}'] = le
            
            elif method == 'frequency':
                # Frequency encoding
                freq_map = df[col].value_counts(normalize=True).to_dict()
                df_result[f"{col}_freq"] = df[col].map(freq_map)
                df_result = df_result.drop(columns=[col])
            
            else:
                # Default to label encoding
                le = LabelEncoder()
                df_result[col] = le.fit_transform(df[col].astype(str))
        
        return df_result
    
    def select_features_correlation(
        self,
        df: pd.DataFrame,
        target_col: str,
        threshold: float = 0.1
    ) -> List[str]:
        """
        Select features based on correlation with target.
        
        Args:
            df: Input dataframe
            target_col: Target column name
            threshold: Minimum absolute correlation
            
        Returns:
            List of selected feature names
        """
        correlations = df.corr()[target_col].abs()
        selected = correlations[correlations >= threshold].index.tolist()
        
        # Remove target itself
        if target_col in selected:
            selected.remove(target_col)
        
        self.selected_features = selected
        return selected
    
    def select_features_kbest(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        k: int = 10,
        task_type: str = 'regression'
    ) -> List[str]:
        """
        Select K best features using statistical tests.
        
        Args:
            X: Features
            y: Target
            k: Number of features to select
            task_type: 'regression' or 'classification'
            
        Returns:
            List of selected feature names
        """
        if task_type == 'regression':
            selector = SelectKBest(score_func=f_regression, k=min(k, X.shape[1]))
        else:
            selector = SelectKBest(score_func=f_classif, k=min(k, X.shape[1]))
        
        selector.fit(X, y)
        
        # Get selected feature names
        mask = selector.get_support()
        selected = X.columns[mask].tolist()
        
        self.selected_features = selected
        return selected
    
    def select_features_rfe(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        n_features: int = 10,
        task_type: str = 'regression'
    ) -> List[str]:
        """
        Select features using Recursive Feature Elimination.
        
        Args:
            X: Features
            y: Target
            n_features: Number of features to select
            task_type: 'regression' or 'classification'
            
        Returns:
            List of selected feature names
        """
        if task_type == 'regression':
            estimator = RandomForestRegressor(n_estimators=50, random_state=42)
        else:
            estimator = RandomForestClassifier(n_estimators=50, random_state=42)
        
        selector = RFE(estimator, n_features_to_select=min(n_features, X.shape[1]))
        selector.fit(X, y)
        
        # Get selected feature names
        mask = selector.get_support()
        selected = X.columns[mask].tolist()
        
        self.selected_features = selected
        return selected
    
    def select_features_importance(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        threshold: float = 0.01,
        task_type: str = 'regression'
    ) -> List[str]:
        """
        Select features based on tree model importance.
        
        Args:
            X: Features
            y: Target
            threshold: Minimum importance threshold
            task_type: 'regression' or 'classification'
            
        Returns:
            List of selected feature names
        """
        if task_type == 'regression':
            model = RandomForestRegressor(n_estimators=100, random_state=42)
        else:
            model = RandomForestClassifier(n_estimators=100, random_state=42)
        
        model.fit(X, y)
        
        # Get feature importances
        importances = pd.Series(model.feature_importances_, index=X.columns)
        selected = importances[importances >= threshold].index.tolist()
        
        self.selected_features = selected
        return selected
    
    def remove_low_variance_features(
        self,
        df: pd.DataFrame,
        threshold: float = 0.01
    ) -> pd.DataFrame:
        """
        Remove features with low variance.
        
        Args:
            df: Input dataframe
            threshold: Variance threshold
            
        Returns:
            DataFrame with low variance features removed
        """
        variances = df.var()
        high_variance_cols = variances[variances > threshold].index.tolist()
        
        return df[high_variance_cols]
    
    def remove_correlated_features(
        self,
        df: pd.DataFrame,
        threshold: float = 0.95
    ) -> pd.DataFrame:
        """
        Remove highly correlated features.
        
        Args:
            df: Input dataframe
            threshold: Correlation threshold
            
        Returns:
            DataFrame with correlated features removed
        """
        corr_matrix = df.corr().abs()
        
        # Get upper triangle
        upper = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )
        
        # Find features with correlation greater than threshold
        to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
        
        return df.drop(columns=to_drop)
    
    def auto_feature_engineering(
        self,
        df: pd.DataFrame,
        target_col: str,
        task_type: str = 'regression',
        create_polynomial: bool = True,
        create_interactions: bool = True,
        polynomial_degree: int = 2
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        Automatically engineer features.
        
        Args:
            df: Input dataframe
            target_col: Target column name
            task_type: 'regression' or 'classification'
            create_polynomial: Whether to create polynomial features
            create_interactions: Whether to create interaction features
            polynomial_degree: Degree for polynomial features
            
        Returns:
            Tuple of (engineered dataframe, selected feature names)
        """
        df_result = df.copy()
        
        # Separate numeric and categorical columns
        numeric_cols = df_result.select_dtypes(include=[np.number]).columns.tolist()
        if target_col in numeric_cols:
            numeric_cols.remove(target_col)
        
        categorical_cols = df_result.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # Encode categorical features
        if categorical_cols:
            df_result = self.encode_categorical_features(
                df_result, categorical_cols, method='label'
            )
        
        # Create polynomial features
        if create_polynomial and len(numeric_cols) > 0:
            df_result = self.create_polynomial_features(
                df_result, numeric_cols[:5], degree=polynomial_degree  # Limit to 5 features
            )
        
        # Create interactions
        if create_interactions and len(numeric_cols) >= 2:
            df_result = self.create_interaction_features(
                df_result, numeric_cols[:3]  # Limit to 3 features
            )
        
        # Remove low variance features
        df_result = self.remove_low_variance_features(df_result)
        
        # Remove highly correlated features
        df_result = self.remove_correlated_features(df_result)
        
        # Select best features
        X = df_result.drop(columns=[target_col])
        y = df_result[target_col]
        
        selected_features = self.select_features_kbest(
            X, y, k=min(20, X.shape[1]), task_type=task_type
        )
        
        return df_result, selected_features
