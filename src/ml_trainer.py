"""ML Training Engine - Train and evaluate models."""

import time
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

from src.ml_model_factory import get_model_instance, get_all_models_for_task
from src.ml_metadata import ModelMetadata, ModelHistory


class MLTrainer:
    """Train and evaluate machine learning models."""
    
    def __init__(self):
        self.history = ModelHistory()
        self.scaler = None
        self.label_encoder = None
    
    def prepare_data(
        self,
        df: pd.DataFrame,
        target_col: str,
        feature_cols: List[str],
        test_size: float = 0.2,
        random_state: int = 42,
        scale_features: bool = True
    ) -> Tuple:
        """
        Prepare data for training.
        
        Args:
            df: Input dataframe
            target_col: Target column name
            feature_cols: List of feature column names
            test_size: Test set proportion
            random_state: Random seed
            scale_features: Whether to scale features
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test, scaler)
        """
        # Remove rows with missing values
        cols_to_check = [target_col] + feature_cols
        df_clean = df[cols_to_check].dropna()
        
        X = df_clean[feature_cols]
        y = df_clean[target_col]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # Scale features if requested
        scaler = None
        if scale_features:
            scaler = StandardScaler()
            X_train = pd.DataFrame(
                scaler.fit_transform(X_train),
                columns=X_train.columns,
                index=X_train.index
            )
            X_test = pd.DataFrame(
                scaler.transform(X_test),
                columns=X_test.columns,
                index=X_test.index
            )
            self.scaler = scaler
        
        return X_train, X_test, y_train, y_test, scaler
    
    def train_regression_model(
        self,
        model_key: str,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        params: Optional[Dict] = None
    ) -> Dict:
        """
        Train a regression model.
        
        Args:
            model_key: Model identifier
            X_train, y_train: Training data
            X_test, y_test: Test data
            params: Optional model parameters
            
        Returns:
            Dictionary with model, predictions, and metrics
        """
        # Get model instance
        model = get_model_instance('regression', model_key, params)
        
        # Train model
        start_time = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - start_time
        
        # Make predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Calculate metrics
        train_metrics = self._calculate_regression_metrics(y_train, y_train_pred)
        test_metrics = self._calculate_regression_metrics(y_test, y_test_pred)
        
        # Get feature importance if available
        feature_importance = self._get_feature_importance(model, X_train.columns)
        
        # Create metadata
        from src.ml_models_registry import get_model_info
        model_info = get_model_info('regression', model_key)
        
        metadata = ModelMetadata(
            model_name=model_info['name'],
            task_type='regression',
            model_key=model_key
        )
        metadata.set_training_info(
            n_samples_train=len(X_train),
            n_samples_test=len(X_test),
            n_features=len(X_train.columns),
            feature_names=list(X_train.columns),
            target_name=y_train.name if hasattr(y_train, 'name') else 'target'
        )
        metadata.set_hyperparameters(model.get_params())
        metadata.set_training_time(training_time)
        metadata.set_metrics(train_metrics, split='train')
        metadata.set_metrics(test_metrics, split='test')
        
        if feature_importance:
            metadata.set_feature_importance(feature_importance)
        
        # Add to history
        self.history.add_model(metadata)
        
        return {
            'model': model,
            'model_key': model_key,
            'y_train_pred': y_train_pred,
            'y_test_pred': y_test_pred,
            'train_metrics': train_metrics,
            'test_metrics': test_metrics,
            'feature_importance': feature_importance,
            'training_time': training_time,
            'metadata': metadata
        }
    
    def train_classification_model(
        self,
        model_key: str,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        params: Optional[Dict] = None
    ) -> Dict:
        """
        Train a classification model.
        
        Args:
            model_key: Model identifier
            X_train, y_train: Training data
            X_test, y_test: Test data
            params: Optional model parameters
            
        Returns:
            Dictionary with model, predictions, and metrics
        """
        # Get model instance
        model = get_model_instance('classification', model_key, params)
        
        # Train model
        start_time = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - start_time
        
        # Make predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Get probabilities if available
        y_test_proba = None
        if hasattr(model, 'predict_proba'):
            y_test_proba = model.predict_proba(X_test)
        
        # Calculate metrics
        train_metrics = self._calculate_classification_metrics(y_train, y_train_pred)
        test_metrics = self._calculate_classification_metrics(y_test, y_test_pred, y_test_proba)
        
        # Get feature importance if available
        feature_importance = self._get_feature_importance(model, X_train.columns)
        
        # Create metadata
        from src.ml_models_registry import get_model_info
        model_info = get_model_info('classification', model_key)
        
        metadata = ModelMetadata(
            model_name=model_info['name'],
            task_type='classification',
            model_key=model_key
        )
        metadata.set_training_info(
            n_samples_train=len(X_train),
            n_samples_test=len(X_test),
            n_features=len(X_train.columns),
            feature_names=list(X_train.columns),
            target_name=y_train.name if hasattr(y_train, 'name') else 'target'
        )
        metadata.set_hyperparameters(model.get_params())
        metadata.set_training_time(training_time)
        metadata.set_metrics(train_metrics, split='train')
        metadata.set_metrics(test_metrics, split='test')
        
        if feature_importance:
            metadata.set_feature_importance(feature_importance)
        
        # Add to history
        self.history.add_model(metadata)
        
        return {
            'model': model,
            'model_key': model_key,
            'y_train_pred': y_train_pred,
            'y_test_pred': y_test_pred,
            'y_test_proba': y_test_proba,
            'train_metrics': train_metrics,
            'test_metrics': test_metrics,
            'feature_importance': feature_importance,
            'training_time': training_time,
            'metadata': metadata,
            'confusion_matrix': confusion_matrix(y_test, y_test_pred)
        }
    
    def _calculate_regression_metrics(self, y_true, y_pred) -> Dict:
        """Calculate regression metrics."""
        return {
            'r2': float(r2_score(y_true, y_pred)),
            'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
            'mae': float(mean_absolute_error(y_true, y_pred)),
            'mse': float(mean_squared_error(y_true, y_pred))
        }
    
    def _calculate_classification_metrics(self, y_true, y_pred, y_proba=None) -> Dict:
        """Calculate classification metrics."""
        metrics = {
            'accuracy': float(accuracy_score(y_true, y_pred)),
            'precision': float(precision_score(y_true, y_pred, average='weighted', zero_division=0)),
            'recall': float(recall_score(y_true, y_pred, average='weighted', zero_division=0)),
            'f1': float(f1_score(y_true, y_pred, average='weighted', zero_division=0))
        }
        
        # Add AUC if probabilities available and binary classification
        if y_proba is not None and len(np.unique(y_true)) == 2:
            try:
                metrics['auc'] = float(roc_auc_score(y_true, y_proba[:, 1]))
            except:
                pass
        
        return metrics
    
    def _get_feature_importance(self, model, feature_names) -> Optional[Dict]:
        """Extract feature importance from model."""
        importance = None
        
        # Linear models - coefficients
        if hasattr(model, 'coef_'):
            coef = model.coef_
            if len(coef.shape) > 1:
                coef = np.abs(coef).mean(axis=0)
            importance = dict(zip(feature_names, coef))
        
        # Tree-based models - feature_importances_
        elif hasattr(model, 'feature_importances_'):
            importance = dict(zip(feature_names, model.feature_importances_))
        
        return importance
    
    def cross_validate_model(
        self,
        model_key: str,
        task_type: str,
        X: pd.DataFrame,
        y: pd.Series,
        cv: int = 5,
        params: Optional[Dict] = None
    ) -> Dict:
        """
        Perform cross-validation on a model.
        
        Args:
            model_key: Model identifier
            task_type: 'regression' or 'classification'
            X: Features
            y: Target
            cv: Number of folds
            params: Optional model parameters
            
        Returns:
            Dictionary with CV scores
        """
        model = get_model_instance(task_type, model_key, params)
        
        # Choose scoring metric
        scoring = 'r2' if task_type == 'regression' else 'accuracy'
        
        # Perform cross-validation
        scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)
        
        return {
            'scores': scores,
            'mean': float(scores.mean()),
            'std': float(scores.std()),
            'min': float(scores.min()),
            'max': float(scores.max())
        }


    def train_clustering_model(
        self,
        model_key: str,
        X: pd.DataFrame,
        params: Optional[Dict] = None
    ) -> Dict:
        """
        Train a clustering model.
        
        Args:
            model_key: Model identifier
            X: Features (no target for unsupervised)
            params: Optional model parameters
            
        Returns:
            Dictionary with model, labels, and metrics
        """
        from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
        
        # Get model instance
        model = get_model_instance('clustering', model_key, params)
        
        # Train model
        start_time = time.time()
        labels = model.fit_predict(X)
        training_time = time.time() - start_time
        
        # Calculate clustering metrics
        n_clusters = len(np.unique(labels))
        metrics = {}
        
        if n_clusters > 1 and n_clusters < len(X):
            try:
                metrics['silhouette'] = float(silhouette_score(X, labels))
                metrics['davies_bouldin'] = float(davies_bouldin_score(X, labels))
                metrics['calinski_harabasz'] = float(calinski_harabasz_score(X, labels))
            except:
                pass
        
        metrics['n_clusters'] = int(n_clusters)
        metrics['n_samples'] = len(X)
        
        # Cluster sizes
        unique, counts = np.unique(labels, return_counts=True)
        cluster_sizes = dict(zip([int(u) for u in unique], [int(c) for c in counts]))
        
        # Create metadata
        from src.ml_models_registry import get_model_info
        model_info = get_model_info('clustering', model_key)
        
        metadata = ModelMetadata(
            model_name=model_info['name'],
            task_type='clustering',
            model_key=model_key
        )
        metadata.set_training_info(
            n_samples_train=len(X),
            n_samples_test=0,
            n_features=len(X.columns),
            feature_names=list(X.columns),
            target_name='cluster_labels'
        )
        metadata.set_hyperparameters(model.get_params())
        metadata.set_training_time(training_time)
        metadata.set_metrics(metrics)
        
        # Add to history
        self.history.add_model(metadata)
        
        return {
            'model': model,
            'model_key': model_key,
            'labels': labels,
            'metrics': metrics,
            'cluster_sizes': cluster_sizes,
            'training_time': training_time,
            'metadata': metadata
        }
    
    def train_dimensionality_reduction(
        self,
        model_key: str,
        X: pd.DataFrame,
        params: Optional[Dict] = None
    ) -> Dict:
        """
        Train a dimensionality reduction model.
        
        Args:
            model_key: Model identifier
            X: Features
            params: Optional model parameters
            
        Returns:
            Dictionary with model and transformed data
        """
        # Get model instance
        model = get_model_instance('dimensionality_reduction', model_key, params)
        
        # Train and transform
        start_time = time.time()
        X_transformed = model.fit_transform(X)
        training_time = time.time() - start_time
        
        # Calculate variance explained if available (PCA)
        metrics = {
            'n_components': X_transformed.shape[1],
            'original_features': X.shape[1]
        }
        
        if hasattr(model, 'explained_variance_ratio_'):
            metrics['explained_variance'] = float(model.explained_variance_ratio_.sum())
            metrics['explained_variance_per_component'] = model.explained_variance_ratio_.tolist()
        
        # Create metadata
        from src.ml_models_registry import get_model_info
        model_info = get_model_info('dimensionality_reduction', model_key)
        
        metadata = ModelMetadata(
            model_name=model_info['name'],
            task_type='dimensionality_reduction',
            model_key=model_key
        )
        metadata.set_training_info(
            n_samples_train=len(X),
            n_samples_test=0,
            n_features=len(X.columns),
            feature_names=list(X.columns),
            target_name='reduced_features'
        )
        metadata.set_hyperparameters(model.get_params())
        metadata.set_training_time(training_time)
        metadata.set_metrics(metrics)
        
        # Add to history
        self.history.add_model(metadata)
        
        return {
            'model': model,
            'model_key': model_key,
            'X_transformed': X_transformed,
            'metrics': metrics,
            'training_time': training_time,
            'metadata': metadata
        }
    
    def find_optimal_clusters(
        self,
        X: pd.DataFrame,
        max_clusters: int = 10,
        method: str = 'elbow'
    ) -> Dict:
        """
        Find optimal number of clusters using elbow method or silhouette analysis.
        
        Args:
            X: Features
            max_clusters: Maximum number of clusters to try
            method: 'elbow' or 'silhouette'
            
        Returns:
            Dictionary with scores for each k
        """
        from sklearn.cluster import KMeans
        
        scores = []
        k_range = range(2, max_clusters + 1)
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(X)
            
            if method == 'elbow':
                score = kmeans.inertia_
            else:  # silhouette
                from sklearn.metrics import silhouette_score
                score = silhouette_score(X, labels)
            
            scores.append(score)
        
        return {
            'k_values': list(k_range),
            'scores': scores,
            'method': method
        }
