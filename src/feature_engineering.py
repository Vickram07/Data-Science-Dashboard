"""Feature Engineering Tools - Create, Transform, and Select Features."""

import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures, StandardScaler, MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_classif, f_regression, RFE, mutual_info_classif, mutual_info_regression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTEENN, SMOTETomek
import streamlit as st
from typing import List, Dict, Tuple


class FeatureCreator:
    """Create new features from existing ones."""
    
    @staticmethod
    def create_polynomial_features(df: pd.DataFrame, columns: List[str], degree: int = 2) -> pd.DataFrame:
        """Create polynomial features."""
        # Get numeric columns
        numeric_data = df[columns].select_dtypes(include=[np.number])
        
        if len(numeric_data.columns) == 0:
            raise ValueError("No numeric columns selected")
        
        # Check for missing values and handle them
        if numeric_data.isnull().any().any():
            st.warning("⚠️ Missing values detected. Filling with column means for polynomial feature creation.")
            # Fill missing values with mean for polynomial features
            numeric_data = numeric_data.fillna(numeric_data.mean())
        
        poly = PolynomialFeatures(degree=degree, include_bias=False)
        
        # Create polynomial features
        poly_features = poly.fit_transform(numeric_data)
        feature_names = poly.get_feature_names_out(numeric_data.columns)
        
        # Create new dataframe
        poly_df = pd.DataFrame(poly_features, columns=feature_names, index=df.index)
        
        # Combine with original
        result_df = pd.concat([df, poly_df], axis=1)
        
        return result_df
    
    @staticmethod
    def create_interaction_features(df: pd.DataFrame, col1: str, col2: str, operations: List[str] = ['multiply', 'add', 'subtract', 'divide']) -> pd.DataFrame:
        """Create interaction features between two columns."""
        result_df = df.copy()
        
        if 'multiply' in operations:
            result_df[f'{col1}_x_{col2}'] = df[col1] * df[col2]
        
        if 'add' in operations:
            result_df[f'{col1}_plus_{col2}'] = df[col1] + df[col2]
        
        if 'subtract' in operations:
            result_df[f'{col1}_minus_{col2}'] = df[col1] - df[col2]
        
        if 'divide' in operations and (df[col2] != 0).all():
            result_df[f'{col1}_div_{col2}'] = df[col1] / df[col2]
        
        return result_df
    
    @staticmethod
    def create_mathematical_transforms(df: pd.DataFrame, columns: List[str], transforms: List[str] = ['log', 'sqrt', 'square']) -> pd.DataFrame:
        """Apply mathematical transformations."""
        result_df = df.copy()
        
        for col in columns:
            if 'log' in transforms:
                # Log transform (add 1 to handle zeros)
                if (df[col] >= 0).all():
                    result_df[f'{col}_log'] = np.log1p(df[col])
            
            if 'sqrt' in transforms:
                # Square root (only for non-negative)
                if (df[col] >= 0).all():
                    result_df[f'{col}_sqrt'] = np.sqrt(df[col])
            
            if 'square' in transforms:
                result_df[f'{col}_squared'] = df[col] ** 2
            
            if 'cube' in transforms:
                result_df[f'{col}_cubed'] = df[col] ** 3
            
            if 'reciprocal' in transforms:
                if (df[col] != 0).all():
                    result_df[f'{col}_reciprocal'] = 1 / df[col]
        
        return result_df
    
    @staticmethod
    def create_binning_features(df: pd.DataFrame, column: str, n_bins: int = 5, strategy: str = 'quantile') -> pd.DataFrame:
        """Create binned/discretized features."""
        result_df = df.copy()
        
        if strategy == 'quantile':
            result_df[f'{column}_binned'] = pd.qcut(df[column], q=n_bins, labels=False, duplicates='drop')
        elif strategy == 'uniform':
            result_df[f'{column}_binned'] = pd.cut(df[column], bins=n_bins, labels=False)
        
        return result_df


class DateFeatureExtractor:
    """Extract features from datetime columns."""
    
    @staticmethod
    def extract_date_features(df: pd.DataFrame, date_column: str) -> pd.DataFrame:
        """Extract comprehensive date features."""
        result_df = df.copy()
        
        # Convert to datetime if not already
        if not pd.api.types.is_datetime64_any_dtype(result_df[date_column]):
            result_df[date_column] = pd.to_datetime(result_df[date_column], errors='coerce')
        
        date_col = result_df[date_column]
        
        # Basic components
        result_df[f'{date_column}_year'] = date_col.dt.year
        result_df[f'{date_column}_month'] = date_col.dt.month
        result_df[f'{date_column}_day'] = date_col.dt.day
        result_df[f'{date_column}_dayofweek'] = date_col.dt.dayofweek
        result_df[f'{date_column}_dayofyear'] = date_col.dt.dayofyear
        result_df[f'{date_column}_quarter'] = date_col.dt.quarter
        result_df[f'{date_column}_week'] = date_col.dt.isocalendar().week
        
        # Boolean features
        result_df[f'{date_column}_is_weekend'] = date_col.dt.dayofweek.isin([5, 6]).astype(int)
        result_df[f'{date_column}_is_month_start'] = date_col.dt.is_month_start.astype(int)
        result_df[f'{date_column}_is_month_end'] = date_col.dt.is_month_end.astype(int)
        result_df[f'{date_column}_is_quarter_start'] = date_col.dt.is_quarter_start.astype(int)
        result_df[f'{date_column}_is_quarter_end'] = date_col.dt.is_quarter_end.astype(int)
        
        # Time components (if time exists)
        if date_col.dt.hour.notna().any():
            result_df[f'{date_column}_hour'] = date_col.dt.hour
            result_df[f'{date_column}_minute'] = date_col.dt.minute
        
        return result_df


class FeatureSelector:
    """Select best features using various methods."""
    
    @staticmethod
    def select_by_correlation(df: pd.DataFrame, target: str, threshold: float = 0.5) -> List[str]:
        """Select features based on correlation with target."""
        numeric_df = df.select_dtypes(include=[np.number])
        
        if target not in numeric_df.columns:
            raise ValueError(f"Target '{target}' must be numeric")
        
        correlations = numeric_df.corr()[target].abs().sort_values(ascending=False)
        selected = correlations[correlations >= threshold].index.tolist()
        
        # Remove target itself
        if target in selected:
            selected.remove(target)
        
        return selected
    
    @staticmethod
    def select_by_variance(df: pd.DataFrame, threshold: float = 0.01) -> List[str]:
        """Remove low variance features."""
        numeric_df = df.select_dtypes(include=[np.number])
        variances = numeric_df.var()
        
        selected = variances[variances >= threshold].index.tolist()
        return selected
    
    @staticmethod
    def select_k_best(X: pd.DataFrame, y: pd.Series, k: int = 10, task: str = 'regression') -> List[str]:
        """Select K best features using statistical tests."""
        if task == 'regression':
            selector = SelectKBest(score_func=f_regression, k=min(k, X.shape[1]))
        else:
            selector = SelectKBest(score_func=f_classif, k=min(k, X.shape[1]))
        
        selector.fit(X, y)
        selected_indices = selector.get_support(indices=True)
        selected_features = X.columns[selected_indices].tolist()
        
        return selected_features
    
    @staticmethod
    def select_by_rfe(X: pd.DataFrame, y: pd.Series, n_features: int = 10, task: str = 'regression') -> List[str]:
        """Recursive Feature Elimination."""
        if task == 'regression':
            estimator = RandomForestRegressor(n_estimators=50, random_state=42)
        else:
            estimator = RandomForestClassifier(n_estimators=50, random_state=42)
        
        rfe = RFE(estimator, n_features_to_select=min(n_features, X.shape[1]))
        rfe.fit(X, y)
        
        selected_features = X.columns[rfe.support_].tolist()
        return selected_features
    
    @staticmethod
    def select_by_importance(X: pd.DataFrame, y: pd.Series, threshold: float = 0.01, task: str = 'regression') -> List[str]:
        """Select features by model importance."""
        if task == 'regression':
            model = RandomForestRegressor(n_estimators=100, random_state=42)
        else:
            model = RandomForestClassifier(n_estimators=100, random_state=42)
        
        model.fit(X, y)
        importances = pd.Series(model.feature_importances_, index=X.columns)
        
        selected = importances[importances >= threshold].index.tolist()
        return selected


class ImbalanceHandler:
    """Handle imbalanced datasets."""
    
    @staticmethod
    def apply_smote(X: pd.DataFrame, y: pd.Series, sampling_strategy: str = 'auto') -> Tuple[pd.DataFrame, pd.Series]:
        """Apply SMOTE oversampling."""
        smote = SMOTE(sampling_strategy=sampling_strategy, random_state=42)
        X_resampled, y_resampled = smote.fit_resample(X, y)
        
        return pd.DataFrame(X_resampled, columns=X.columns), pd.Series(y_resampled, name=y.name)
    
    @staticmethod
    def apply_adasyn(X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        """Apply ADASYN oversampling."""
        adasyn = ADASYN(random_state=42)
        X_resampled, y_resampled = adasyn.fit_resample(X, y)
        
        return pd.DataFrame(X_resampled, columns=X.columns), pd.Series(y_resampled, name=y.name)
    
    @staticmethod
    def apply_undersampling(X: pd.DataFrame, y: pd.Series, sampling_strategy: str = 'auto') -> Tuple[pd.DataFrame, pd.Series]:
        """Apply random undersampling."""
        rus = RandomUnderSampler(sampling_strategy=sampling_strategy, random_state=42)
        X_resampled, y_resampled = rus.fit_resample(X, y)
        
        return pd.DataFrame(X_resampled, columns=X.columns), pd.Series(y_resampled, name=y.name)
    
    @staticmethod
    def apply_smote_tomek(X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        """Apply SMOTE + Tomek links (combined over/under sampling)."""
        smt = SMOTETomek(random_state=42)
        X_resampled, y_resampled = smt.fit_resample(X, y)
        
        return pd.DataFrame(X_resampled, columns=X.columns), pd.Series(y_resampled, name=y.name)
    
    @staticmethod
    def get_class_distribution(y: pd.Series) -> Dict:
        """Get class distribution information."""
        value_counts = y.value_counts()
        total = len(y)
        
        return {
            'counts': value_counts.to_dict(),
            'percentages': (value_counts / total * 100).to_dict(),
            'imbalance_ratio': value_counts.max() / value_counts.min() if value_counts.min() > 0 else float('inf')
        }


def create_feature_engineering_ui(df: pd.DataFrame) -> pd.DataFrame:
    """Create feature engineering UI."""
    st.markdown("### 🔧 Feature Engineering Tools")
    
    st.info("💡 Create new features to improve your ML models!")
    
    # Feature engineering mode
    fe_mode = st.selectbox(
        "Select Feature Engineering Method:",
        [
            "🔢 Polynomial Features",
            "🔗 Interaction Features",
            "📐 Mathematical Transforms",
            "📊 Binning/Discretization",
            "📅 Date Feature Extraction",
            "🎯 Feature Selection",
            "⚖️ Handle Imbalanced Data"
        ]
    )
    
    result_df = df.copy()
    
    if fe_mode == "🔢 Polynomial Features":
        st.markdown("#### Create Polynomial Features")
        st.info("Generate polynomial and interaction features (e.g., x², x³, x*y)")
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        selected_cols = st.multiselect("Select columns:", numeric_cols, default=numeric_cols[:min(3, len(numeric_cols))])
        degree = st.slider("Polynomial degree:", 2, 4, 2)
        
        if st.button("🚀 Create Polynomial Features", type="primary"):
            with st.spinner("Creating features..."):
                result_df = FeatureCreator.create_polynomial_features(df, selected_cols, degree)
                new_features = len(result_df.columns) - len(df.columns)
                st.success(f"✅ Created {new_features} new polynomial features!")
                st.session_state.df = result_df
                st.rerun()
    
    elif fe_mode == "🔗 Interaction Features":
        st.markdown("#### Create Interaction Features")
        st.info("Combine two features using mathematical operations")
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        col1 = st.selectbox("First column:", numeric_cols)
        col2 = st.selectbox("Second column:", [c for c in numeric_cols if c != col1])
        operations = st.multiselect("Operations:", ['multiply', 'add', 'subtract', 'divide'], default=['multiply'])
        
        if st.button("🚀 Create Interactions", type="primary"):
            with st.spinner("Creating interactions..."):
                result_df = FeatureCreator.create_interaction_features(df, col1, col2, operations)
                new_features = len(result_df.columns) - len(df.columns)
                st.success(f"✅ Created {new_features} interaction features!")
                st.session_state.df = result_df
                st.rerun()
    
    elif fe_mode == "📐 Mathematical Transforms":
        st.markdown("#### Apply Mathematical Transformations")
        st.info("Transform features using log, sqrt, square, etc.")
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        selected_cols = st.multiselect("Select columns:", numeric_cols)
        transforms = st.multiselect("Transformations:", ['log', 'sqrt', 'square', 'cube', 'reciprocal'], default=['log', 'sqrt'])
        
        if st.button("🚀 Apply Transforms", type="primary"):
            with st.spinner("Applying transformations..."):
                result_df = FeatureCreator.create_mathematical_transforms(df, selected_cols, transforms)
                new_features = len(result_df.columns) - len(df.columns)
                st.success(f"✅ Created {new_features} transformed features!")
                st.session_state.df = result_df
                st.rerun()
    
    elif fe_mode == "📊 Binning/Discretization":
        st.markdown("#### Bin Continuous Features")
        st.info("Convert continuous features into discrete bins")
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        column = st.selectbox("Select column:", numeric_cols)
        n_bins = st.slider("Number of bins:", 2, 20, 5)
        strategy = st.radio("Strategy:", ['quantile', 'uniform'])
        
        if st.button("🚀 Create Bins", type="primary"):
            with st.spinner("Creating bins..."):
                result_df = FeatureCreator.create_binning_features(df, column, n_bins, strategy)
                st.success(f"✅ Created binned feature: {column}_binned!")
                st.session_state.df = result_df
                st.rerun()
    
    elif fe_mode == "📅 Date Feature Extraction":
        st.markdown("#### Extract Date Features")
        st.info("Extract year, month, day, weekday, etc. from date columns")
        
        # Try to find date columns
        date_cols = []
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]) or 'date' in col.lower() or 'time' in col.lower():
                date_cols.append(col)
        
        if not date_cols:
            st.warning("⚠️ No date columns detected. Try converting a column to datetime first.")
        else:
            date_column = st.selectbox("Select date column:", date_cols)
            
            if st.button("🚀 Extract Date Features", type="primary"):
                with st.spinner("Extracting date features..."):
                    result_df = DateFeatureExtractor.extract_date_features(df, date_column)
                    new_features = len(result_df.columns) - len(df.columns)
                    st.success(f"✅ Extracted {new_features} date features!")
                    st.session_state.df = result_df
                    st.rerun()
    
    elif fe_mode == "🎯 Feature Selection":
        st.markdown("#### Select Best Features")
        st.info("Identify and keep only the most important features")
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        target = st.selectbox("Target variable:", numeric_cols)
        features = [c for c in numeric_cols if c != target]
        
        method = st.selectbox("Selection method:", [
            "Correlation",
            "K-Best (Statistical)",
            "RFE (Recursive Feature Elimination)",
            "Feature Importance (Random Forest)"
        ])
        
        if method == "Correlation":
            threshold = st.slider("Correlation threshold:", 0.0, 1.0, 0.3, 0.05)
            if st.button("🚀 Select Features", type="primary"):
                selected = FeatureSelector.select_by_correlation(df, target, threshold)
                st.success(f"✅ Selected {len(selected)} features with correlation >= {threshold}")
                st.write("**Selected features:**", selected)
        
        elif method == "K-Best (Statistical)":
            k = st.slider("Number of features:", 1, len(features), min(10, len(features)))
            task = st.radio("Task type:", ['regression', 'classification'])
            if st.button("🚀 Select Features", type="primary"):
                X = df[features]
                y = df[target]
                selected = FeatureSelector.select_k_best(X, y, k, task)
                st.success(f"✅ Selected top {len(selected)} features")
                st.write("**Selected features:**", selected)
        
        elif method == "RFE (Recursive Feature Elimination)":
            n_features = st.slider("Number of features:", 1, len(features), min(10, len(features)))
            task = st.radio("Task type:", ['regression', 'classification'])
            if st.button("🚀 Select Features", type="primary"):
                with st.spinner("Running RFE..."):
                    X = df[features]
                    y = df[target]
                    selected = FeatureSelector.select_by_rfe(X, y, n_features, task)
                    st.success(f"✅ Selected {len(selected)} features using RFE")
                    st.write("**Selected features:**", selected)
        
        else:  # Feature Importance
            threshold = st.slider("Importance threshold:", 0.0, 0.5, 0.01, 0.01)
            task = st.radio("Task type:", ['regression', 'classification'])
            if st.button("🚀 Select Features", type="primary"):
                with st.spinner("Computing feature importance..."):
                    X = df[features]
                    y = df[target]
                    selected = FeatureSelector.select_by_importance(X, y, threshold, task)
                    st.success(f"✅ Selected {len(selected)} important features")
                    st.write("**Selected features:**", selected)
    
    elif fe_mode == "⚖️ Handle Imbalanced Data":
        st.markdown("#### Handle Imbalanced Classification Data")
        st.info("Balance class distribution using SMOTE, ADASYN, or undersampling")
        
        # Check if we have a classification target
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        target = st.selectbox("Target variable:", categorical_cols + numeric_cols)
        
        # Show current distribution
        dist = ImbalanceHandler.get_class_distribution(df[target])
        st.markdown("**Current Class Distribution:**")
        col1, col2 = st.columns(2)
        with col1:
            st.write("Counts:", dist['counts'])
        with col2:
            st.write("Percentages:", {k: f"{v:.1f}%" for k, v in dist['percentages'].items()})
        
        st.metric("Imbalance Ratio", f"{dist['imbalance_ratio']:.2f}:1")
        
        if dist['imbalance_ratio'] > 1.5:
            st.warning(f"⚠️ Dataset is imbalanced (ratio: {dist['imbalance_ratio']:.2f}:1)")
        else:
            st.success("✅ Dataset is relatively balanced")
        
        method = st.selectbox("Balancing method:", [
            "SMOTE (Synthetic Minority Over-sampling)",
            "ADASYN (Adaptive Synthetic Sampling)",
            "Random Under-sampling",
            "SMOTE + Tomek Links (Combined)"
        ])
        
        features = [c for c in numeric_cols if c != target]
        
        if st.button("🚀 Balance Dataset", type="primary"):
            with st.spinner(f"Applying {method}..."):
                X = df[features]
                y = df[target]
                
                if "SMOTE" in method and "Tomek" not in method:
                    X_res, y_res = ImbalanceHandler.apply_smote(X, y)
                elif "ADASYN" in method:
                    X_res, y_res = ImbalanceHandler.apply_adasyn(X, y)
                elif "Under-sampling" in method:
                    X_res, y_res = ImbalanceHandler.apply_undersampling(X, y)
                else:  # SMOTE + Tomek
                    X_res, y_res = ImbalanceHandler.apply_smote_tomek(X, y)
                
                # Create new dataframe
                result_df = X_res.copy()
                result_df[target] = y_res
                
                # Show new distribution
                new_dist = ImbalanceHandler.get_class_distribution(result_df[target])
                st.success(f"✅ Balanced dataset! New size: {len(result_df)} rows")
                st.write("**New distribution:**", new_dist['counts'])
                st.metric("New Imbalance Ratio", f"{new_dist['imbalance_ratio']:.2f}:1")
                
                st.session_state.df = result_df
                st.rerun()
    
    return result_df
