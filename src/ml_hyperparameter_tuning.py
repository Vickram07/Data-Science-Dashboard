"""Hyperparameter Tuning using Grid Search, Random Search, and Optuna."""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
import warnings

warnings.filterwarnings('ignore')

try:
    import optuna
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False


class HyperparameterTuner:
    """Tune model hyperparameters."""
    
    def __init__(self):
        self.best_params = None
        self.best_score = None
        self.tuning_history = []
    
    def grid_search(
        self,
        model: Any,
        param_grid: Dict,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        cv: int = 5,
        scoring: str = 'r2'
    ) -> Dict:
        """
        Perform grid search.
        
        Args:
            model: Model to tune
            param_grid: Parameter grid
            X_train: Training features
            y_train: Training target
            cv: Cross-validation folds
            scoring: Scoring metric
            
        Returns:
            Dictionary with results
        """
        grid_search = GridSearchCV(
            model,
            param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            verbose=0
        )
        
        grid_search.fit(X_train, y_train)
        
        self.best_params = grid_search.best_params_
        self.best_score = grid_search.best_score_
        
        # Get results
        results = pd.DataFrame(grid_search.cv_results_)
        
        return {
            'best_params': self.best_params,
            'best_score': float(self.best_score),
            'all_results': results,
            'best_estimator': grid_search.best_estimator_
        }
    
    def random_search(
        self,
        model: Any,
        param_distributions: Dict,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        n_iter: int = 50,
        cv: int = 5,
        scoring: str = 'r2'
    ) -> Dict:
        """
        Perform random search.
        
        Args:
            model: Model to tune
            param_distributions: Parameter distributions
            X_train: Training features
            y_train: Training target
            n_iter: Number of iterations
            cv: Cross-validation folds
            scoring: Scoring metric
            
        Returns:
            Dictionary with results
        """
        random_search = RandomizedSearchCV(
            model,
            param_distributions,
            n_iter=n_iter,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            verbose=0,
            random_state=42
        )
        
        random_search.fit(X_train, y_train)
        
        self.best_params = random_search.best_params_
        self.best_score = random_search.best_score_
        
        # Get results
        results = pd.DataFrame(random_search.cv_results_)
        
        return {
            'best_params': self.best_params,
            'best_score': float(self.best_score),
            'all_results': results,
            'best_estimator': random_search.best_estimator_
        }
    
    def optuna_search(
        self,
        model_class: Any,
        param_space: Dict,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        n_trials: int = 100,
        cv: int = 5,
        scoring: str = 'r2'
    ) -> Dict:
        """
        Perform Bayesian optimization using Optuna.
        
        Args:
            model_class: Model class (not instance)
            param_space: Parameter space definition
            X_train: Training features
            y_train: Training target
            n_trials: Number of trials
            cv: Cross-validation folds
            scoring: Scoring metric
            
        Returns:
            Dictionary with results
        """
        if not OPTUNA_AVAILABLE:
            raise ImportError("Optuna not installed. Install with: pip install optuna")
        
        from sklearn.model_selection import cross_val_score
        
        def objective(trial):
            # Sample parameters
            params = {}
            for param_name, param_config in param_space.items():
                if param_config['type'] == 'int':
                    params[param_name] = trial.suggest_int(
                        param_name,
                        param_config['range'][0],
                        param_config['range'][1]
                    )
                elif param_config['type'] == 'float':
                    if param_config.get('log_scale', False):
                        params[param_name] = trial.suggest_float(
                            param_name,
                            param_config['range'][0],
                            param_config['range'][1],
                            log=True
                        )
                    else:
                        params[param_name] = trial.suggest_float(
                            param_name,
                            param_config['range'][0],
                            param_config['range'][1]
                        )
                elif param_config['type'] == 'categorical':
                    params[param_name] = trial.suggest_categorical(
                        param_name,
                        param_config['options']
                    )
            
            # Create model with params
            model = model_class(**params)
            
            # Cross-validate
            scores = cross_val_score(model, X_train, y_train, cv=cv, scoring=scoring)
            
            return scores.mean()
        
        # Create study
        study = optuna.create_study(
            direction='maximize',
            sampler=optuna.samplers.TPESampler(seed=42)
        )
        
        # Optimize
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        
        self.best_params = study.best_params
        self.best_score = study.best_value
        
        # Get trial history
        trials_df = study.trials_dataframe()
        
        return {
            'best_params': self.best_params,
            'best_score': float(self.best_score),
            'study': study,
            'trials': trials_df,
            'param_importances': optuna.importance.get_param_importances(study)
        }
    
    def get_param_grid_from_registry(self, model_info: Dict) -> Dict:
        """
        Get parameter grid from model registry.
        
        Args:
            model_info: Model information from registry
            
        Returns:
            Parameter grid for grid search
        """
        param_grid = {}
        
        for param_name, param_config in model_info.get('tunable_params', {}).items():
            if param_config['type'] == 'int':
                start, end = param_config['range']
                param_grid[param_name] = list(range(start, end + 1, max(1, (end - start) // 5)))
            elif param_config['type'] == 'float':
                start, end = param_config['range']
                if param_config.get('log_scale', False):
                    param_grid[param_name] = np.logspace(np.log10(start), np.log10(end), 5).tolist()
                else:
                    param_grid[param_name] = np.linspace(start, end, 5).tolist()
            elif param_config['type'] == 'categorical':
                param_grid[param_name] = param_config['options']
        
        return param_grid
    
    def get_param_distributions_from_registry(self, model_info: Dict) -> Dict:
        """
        Get parameter distributions from model registry for random search.
        
        Args:
            model_info: Model information from registry
            
        Returns:
            Parameter distributions
        """
        from scipy.stats import uniform, randint, loguniform
        
        param_distributions = {}
        
        for param_name, param_config in model_info.get('tunable_params', {}).items():
            if param_config['type'] == 'int':
                start, end = param_config['range']
                param_distributions[param_name] = randint(start, end + 1)
            elif param_config['type'] == 'float':
                start, end = param_config['range']
                if param_config.get('log_scale', False):
                    param_distributions[param_name] = loguniform(start, end)
                else:
                    param_distributions[param_name] = uniform(start, end - start)
            elif param_config['type'] == 'categorical':
                param_distributions[param_name] = param_config['options']
        
        return param_distributions
    
    def compare_tuning_methods(
        self,
        model: Any,
        model_class: Any,
        model_info: Dict,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        methods: List[str] = ['grid', 'random', 'optuna']
    ) -> Dict:
        """
        Compare different tuning methods.
        
        Args:
            model: Model instance
            model_class: Model class
            model_info: Model information from registry
            X_train: Training features
            y_train: Training target
            methods: List of methods to compare
            
        Returns:
            Comparison results
        """
        results = {}
        
        if 'grid' in methods:
            param_grid = self.get_param_grid_from_registry(model_info)
            if param_grid:
                results['grid'] = self.grid_search(model, param_grid, X_train, y_train)
        
        if 'random' in methods:
            param_dist = self.get_param_distributions_from_registry(model_info)
            if param_dist:
                results['random'] = self.random_search(model, param_dist, X_train, y_train, n_iter=50)
        
        if 'optuna' in methods and OPTUNA_AVAILABLE:
            param_space = model_info.get('tunable_params', {})
            if param_space:
                results['optuna'] = self.optuna_search(model_class, param_space, X_train, y_train, n_trials=50)
        
        return results
