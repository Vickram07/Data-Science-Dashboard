"""AutoML Engine - Automatically train and compare multiple models."""

import time
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import warnings

from src.ml_trainer import MLTrainer
from src.ml_model_factory import get_models_by_task, recommend_models
from src.ml_models_registry import get_model_info

warnings.filterwarnings('ignore')


class AutoML:
    """Automated Machine Learning - train and compare multiple models."""
    
    def __init__(self, n_jobs: int = -1):
        """
        Initialize AutoML.
        
        Args:
            n_jobs: Number of parallel jobs (-1 for all cores)
        """
        self.n_jobs = n_jobs if n_jobs > 0 else 4
        self.trainer = MLTrainer()
        self.results = {}
        self.best_model = None
    
    def train_all_models(
        self,
        task_type: str,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        models_to_train: Optional[List[str]] = None,
        timeout_per_model: int = 300
    ) -> Dict:
        """
        Train all models for a task type in parallel.
        
        Args:
            task_type: 'regression' or 'classification'
            X_train, y_train: Training data
            X_test, y_test: Test data
            models_to_train: Optional list of model keys (None = all models)
            timeout_per_model: Maximum seconds per model
            
        Returns:
            Dictionary with results for each model
        """
        # Get models to train
        all_models = get_models_by_task(task_type)
        
        if models_to_train:
            models = {k: v for k, v in all_models.items() if k in models_to_train}
        else:
            models = all_models
        
        print(f"🚀 Training {len(models)} {task_type} models...")
        
        results = {}
        start_time = time.time()
        
        # Train models in parallel
        with ThreadPoolExecutor(max_workers=self.n_jobs) as executor:
            future_to_model = {}
            
            for model_key in models.keys():
                if task_type == 'regression':
                    future = executor.submit(
                        self._train_single_regression_model,
                        model_key, X_train, y_train, X_test, y_test
                    )
                else:  # classification
                    future = executor.submit(
                        self._train_single_classification_model,
                        model_key, X_train, y_train, X_test, y_test
                    )
                
                future_to_model[future] = model_key
            
            # Collect results
            for future in as_completed(future_to_model):
                model_key = future_to_model[future]
                try:
                    result = future.result(timeout=timeout_per_model)
                    results[model_key] = result
                    print(f"✅ {result['model_info']['name']} - Done")
                except Exception as e:
                    print(f"❌ {model_key} - Failed: {str(e)}")
                    results[model_key] = {'error': str(e)}
        
        total_time = time.time() - start_time
        print(f"\n⏱️  Total training time: {total_time:.2f}s")
        
        self.results = results
        return results
    
    def _train_single_regression_model(
        self,
        model_key: str,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series
    ) -> Dict:
        """Train a single regression model."""
        try:
            result = self.trainer.train_regression_model(
                model_key, X_train, y_train, X_test, y_test
            )
            
            model_info = get_model_info('regression', model_key)
            result['model_info'] = model_info
            result['success'] = True
            
            return result
        except Exception as e:
            return {'error': str(e), 'success': False}
    
    def _train_single_classification_model(
        self,
        model_key: str,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series
    ) -> Dict:
        """Train a single classification model."""
        try:
            result = self.trainer.train_classification_model(
                model_key, X_train, y_train, X_test, y_test
            )
            
            model_info = get_model_info('classification', model_key)
            result['model_info'] = model_info
            result['success'] = True
            
            return result
        except Exception as e:
            return {'error': str(e), 'success': False}
    
    def get_comparison_table(self, sort_by: Optional[str] = None) -> pd.DataFrame:
        """
        Get comparison table of all trained models.
        
        Args:
            sort_by: Metric to sort by (e.g., 'r2', 'accuracy')
            
        Returns:
            DataFrame with model comparison
        """
        if not self.results:
            return pd.DataFrame()
        
        data = []
        for model_key, result in self.results.items():
            if not result.get('success', False):
                continue
            
            row = {
                'Model': result['model_info']['name'],
                'Category': result['model_info']['category'],
                'Training Time (s)': result['training_time'],
                'Complexity': result['model_info']['complexity'],
                'Interpretability': result['model_info']['interpretability']
            }
            
            # Add metrics
            for metric_name, metric_value in result['test_metrics'].items():
                row[metric_name.upper()] = metric_value
            
            data.append(row)
        
        df = pd.DataFrame(data)
        
        # Sort if requested
        if sort_by and sort_by.upper() in df.columns:
            # For error metrics (lower is better), sort ascending
            error_metrics = ['RMSE', 'MAE', 'MSE', 'MAPE']
            ascending = sort_by.upper() in error_metrics
            df = df.sort_values(sort_by.upper(), ascending=ascending)
        
        return df
    
    def get_best_model(self, metric: str = 'auto') -> Optional[Dict]:
        """
        Get the best performing model.
        
        Args:
            metric: Metric to use for selection ('auto', 'r2', 'accuracy', etc.)
            
        Returns:
            Dictionary with best model result
        """
        if not self.results:
            return None
        
        # Auto-detect metric
        if metric == 'auto':
            # Check if regression or classification
            first_result = next(iter(self.results.values()))
            if 'r2' in first_result.get('test_metrics', {}):
                metric = 'r2'
            elif 'accuracy' in first_result.get('test_metrics', {}):
                metric = 'accuracy'
            else:
                return None
        
        # Filter successful results
        successful_results = {
            k: v for k, v in self.results.items()
            if v.get('success', False) and metric in v.get('test_metrics', {})
        }
        
        if not successful_results:
            return None
        
        # Find best model
        error_metrics = ['rmse', 'mae', 'mse', 'mape']
        if metric.lower() in error_metrics:
            # Lower is better
            best_key = min(
                successful_results.keys(),
                key=lambda k: successful_results[k]['test_metrics'][metric]
            )
        else:
            # Higher is better
            best_key = max(
                successful_results.keys(),
                key=lambda k: successful_results[k]['test_metrics'][metric]
            )
        
        self.best_model = successful_results[best_key]
        return self.best_model
    
    def get_top_n_models(self, n: int = 3, metric: str = 'auto') -> List[Dict]:
        """
        Get top N performing models.
        
        Args:
            n: Number of top models to return
            metric: Metric to use for ranking
            
        Returns:
            List of top model results
        """
        if not self.results:
            return []
        
        # Auto-detect metric
        if metric == 'auto':
            first_result = next(iter(self.results.values()))
            if 'r2' in first_result.get('test_metrics', {}):
                metric = 'r2'
            elif 'accuracy' in first_result.get('test_metrics', {}):
                metric = 'accuracy'
            else:
                return []
        
        # Filter successful results
        successful_results = [
            v for v in self.results.values()
            if v.get('success', False) and metric in v.get('test_metrics', {})
        ]
        
        if not successful_results:
            return []
        
        # Sort models
        error_metrics = ['rmse', 'mae', 'mse', 'mape']
        reverse = metric.lower() not in error_metrics
        
        sorted_results = sorted(
            successful_results,
            key=lambda x: x['test_metrics'][metric],
            reverse=reverse
        )
        
        return sorted_results[:n]
    
    def get_model_recommendations(
        self,
        n_samples: int,
        n_features: int,
        task_type: str,
        priority: str = 'balanced'
    ) -> List[str]:
        """
        Get recommended models based on data characteristics.
        
        Args:
            n_samples: Number of samples
            n_features: Number of features
            task_type: 'regression' or 'classification'
            priority: 'speed', 'accuracy', or 'balanced'
            
        Returns:
            List of recommended model keys
        """
        return recommend_models(
            task_type=task_type,
            n_samples=n_samples,
            n_features=n_features,
            priority=priority
        )
    
    def cross_validate_best_models(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        task_type: str,
        top_n: int = 3,
        cv: int = 5
    ) -> Dict:
        """
        Perform cross-validation on top N models.
        
        Args:
            X: Features
            y: Target
            task_type: 'regression' or 'classification'
            top_n: Number of top models to validate
            cv: Number of folds
            
        Returns:
            Dictionary with CV results
        """
        top_models = self.get_top_n_models(n=top_n)
        
        cv_results = {}
        for model_result in top_models:
            model_key = model_result['model_key']
            
            cv_scores = self.trainer.cross_validate_model(
                model_key=model_key,
                task_type=task_type,
                X=X,
                y=y,
                cv=cv
            )
            
            cv_results[model_key] = {
                'model_name': model_result['model_info']['name'],
                'cv_scores': cv_scores
            }
        
        return cv_results
    
    def generate_summary_report(self) -> str:
        """
        Generate a summary report of AutoML results.
        
        Returns:
            Formatted report string
        """
        if not self.results:
            return "No models trained yet."
        
        report = "# AutoML Summary Report\n\n"
        
        # Overall stats
        total_models = len(self.results)
        successful = sum(1 for r in self.results.values() if r.get('success', False))
        failed = total_models - successful
        
        report += f"## Training Summary\n"
        report += f"- **Total Models**: {total_models}\n"
        report += f"- **Successful**: {successful}\n"
        report += f"- **Failed**: {failed}\n\n"
        
        # Best model
        best = self.get_best_model()
        if best:
            report += f"## Best Model\n"
            report += f"- **Name**: {best['model_info']['name']}\n"
            report += f"- **Category**: {best['model_info']['category']}\n"
            report += f"- **Training Time**: {best['training_time']:.2f}s\n"
            report += f"- **Metrics**:\n"
            for metric, value in best['test_metrics'].items():
                report += f"  - {metric.upper()}: {value:.4f}\n"
            report += "\n"
        
        # Top 3 models
        top_3 = self.get_top_n_models(n=3)
        if top_3:
            report += f"## Top 3 Models\n"
            for i, model in enumerate(top_3, 1):
                report += f"{i}. **{model['model_info']['name']}**\n"
                for metric, value in model['test_metrics'].items():
                    report += f"   - {metric.upper()}: {value:.4f}\n"
            report += "\n"
        
        return report
