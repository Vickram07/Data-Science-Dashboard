"""ML Model Registry - Centralized model definitions and metadata."""

from sklearn.linear_model import (
    LinearRegression, Ridge, Lasso, ElasticNet,
    LogisticRegression, BayesianRidge, SGDRegressor, SGDClassifier,
    PassiveAggressiveRegressor, PassiveAggressiveClassifier,
    HuberRegressor, RANSACRegressor, TheilSenRegressor
)
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import (
    RandomForestRegressor, RandomForestClassifier,
    GradientBoostingRegressor, GradientBoostingClassifier,
    ExtraTreesRegressor, ExtraTreesClassifier,
    AdaBoostRegressor, AdaBoostClassifier,
    BaggingRegressor, BaggingClassifier,
    VotingRegressor, VotingClassifier,
    StackingRegressor, StackingClassifier,
    HistGradientBoostingRegressor, HistGradientBoostingClassifier,
    IsolationForest
)
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.svm import SVC, SVR, OneClassSVM
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier, RadiusNeighborsRegressor, RadiusNeighborsClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.cluster import (
    KMeans, MiniBatchKMeans, DBSCAN, AgglomerativeClustering,
    OPTICS, SpectralClustering, AffinityPropagation,
    MeanShift, Birch
)
from sklearn.mixture import GaussianMixture, BayesianGaussianMixture
from sklearn.decomposition import (
    PCA, TruncatedSVD, FactorAnalysis, FastICA,
    NMF, KernelPCA, IncrementalPCA, SparsePCA
)
from sklearn.manifold import TSNE, Isomap, LocallyLinearEmbedding, MDS, SpectralEmbedding
from sklearn.preprocessing import PolynomialFeatures
from sklearn.gaussian_process import GaussianProcessRegressor, GaussianProcessClassifier
from sklearn.semi_supervised import LabelPropagation, LabelSpreading, SelfTrainingClassifier
from xgboost import XGBRegressor, XGBClassifier, XGBRFRegressor, XGBRFClassifier
from lightgbm import LGBMRegressor, LGBMClassifier
from catboost import CatBoostRegressor, CatBoostClassifier

# Try to import UMAP (optional)
try:
    from umap import UMAP
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False

# Try to import HDBSCAN (optional - separate package)
try:
    import hdbscan
    HDBSCAN_AVAILABLE = True
    HDBSCAN = hdbscan.HDBSCAN
except ImportError:
    HDBSCAN_AVAILABLE = False
    HDBSCAN = None


# Model Registry with complete metadata
MODEL_REGISTRY = {
    'regression': {
        'linear': {
            'name': 'Linear Regression',
            'model_class': LinearRegression,
            'category': 'linear',
            'description': 'Simple linear relationship between features and target',
            'pros': ['Fast training', 'Interpretable', 'No hyperparameters'],
            'cons': ['Assumes linearity', 'Sensitive to outliers'],
            'use_cases': ['Simple relationships', 'Baseline model', 'Feature importance'],
            'complexity': 'low',
            'training_time': 'very_fast',
            'prediction_time': 'very_fast',
            'interpretability': 'high',
            'default_params': {},
            'tunable_params': {},
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 10
        },
        'ridge': {
            'name': 'Ridge Regression',
            'model_class': Ridge,
            'category': 'linear',
            'description': 'Linear regression with L2 regularization',
            'pros': ['Handles multicollinearity', 'Prevents overfitting', 'Stable'],
            'cons': ['Assumes linearity', 'All features retained'],
            'use_cases': ['Multicollinearity', 'Many features', 'Regularization needed'],
            'complexity': 'low',
            'training_time': 'very_fast',
            'prediction_time': 'very_fast',
            'interpretability': 'high',
            'default_params': {'alpha': 1.0},
            'tunable_params': {
                'alpha': {
                    'type': 'float',
                    'range': [0.001, 100],
                    'log_scale': True,
                    'description': 'Regularization strength'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 10
        },
        'lasso': {
            'name': 'Lasso Regression',
            'model_class': Lasso,
            'category': 'linear',
            'description': 'Linear regression with L1 regularization (feature selection)',
            'pros': ['Feature selection', 'Sparse solutions', 'Interpretable'],
            'cons': ['Assumes linearity', 'May drop important features'],
            'use_cases': ['Feature selection', 'High-dimensional data', 'Sparse models'],
            'complexity': 'low',
            'training_time': 'fast',
            'prediction_time': 'very_fast',
            'interpretability': 'high',
            'default_params': {'alpha': 1.0},
            'tunable_params': {
                'alpha': {
                    'type': 'float',
                    'range': [0.001, 100],
                    'log_scale': True,
                    'description': 'Regularization strength'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 10
        },
        'elasticnet': {
            'name': 'ElasticNet Regression',
            'model_class': ElasticNet,
            'category': 'linear',
            'description': 'Linear regression with L1 and L2 regularization',
            'pros': ['Combines Ridge and Lasso', 'Feature selection', 'Handles multicollinearity'],
            'cons': ['Two hyperparameters to tune', 'Assumes linearity'],
            'use_cases': ['Many correlated features', 'Feature selection with stability'],
            'complexity': 'low',
            'training_time': 'fast',
            'prediction_time': 'very_fast',
            'interpretability': 'high',
            'default_params': {'alpha': 1.0, 'l1_ratio': 0.5},
            'tunable_params': {
                'alpha': {
                    'type': 'float',
                    'range': [0.001, 100],
                    'log_scale': True,
                    'description': 'Regularization strength'
                },
                'l1_ratio': {
                    'type': 'float',
                    'range': [0.0, 1.0],
                    'log_scale': False,
                    'description': 'Mix of L1 and L2 (0=Ridge, 1=Lasso)'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 10
        },
        'random_forest': {
            'name': 'Random Forest Regressor',
            'model_class': RandomForestRegressor,
            'category': 'tree_based',
            'description': 'Ensemble of decision trees with bagging',
            'pros': ['Handles non-linearity', 'Feature importance', 'Robust to outliers'],
            'cons': ['Can overfit', 'Less interpretable', 'Slower prediction'],
            'use_cases': ['Non-linear relationships', 'Feature importance', 'Robust predictions'],
            'complexity': 'medium',
            'training_time': 'medium',
            'prediction_time': 'medium',
            'interpretability': 'medium',
            'default_params': {'n_estimators': 100, 'max_depth': None, 'random_state': 42},
            'tunable_params': {
                'n_estimators': {
                    'type': 'int',
                    'range': [50, 500],
                    'log_scale': False,
                    'description': 'Number of trees'
                },
                'max_depth': {
                    'type': 'int',
                    'range': [3, 20],
                    'log_scale': False,
                    'description': 'Maximum tree depth'
                },
                'min_samples_split': {
                    'type': 'int',
                    'range': [2, 20],
                    'log_scale': False,
                    'description': 'Minimum samples to split'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 50
        },
        'xgboost': {
            'name': 'XGBoost Regressor',
            'model_class': XGBRegressor,
            'category': 'gradient_boosting',
            'description': 'Extreme Gradient Boosting - optimized gradient boosting',
            'pros': ['High performance', 'Handles missing values', 'Built-in regularization'],
            'cons': ['Many hyperparameters', 'Can overfit', 'Requires tuning'],
            'use_cases': ['Competitions', 'High accuracy needed', 'Structured data'],
            'complexity': 'high',
            'training_time': 'medium',
            'prediction_time': 'fast',
            'interpretability': 'low',
            'default_params': {
                'n_estimators': 100,
                'learning_rate': 0.1,
                'max_depth': 6,
                'random_state': 42
            },
            'tunable_params': {
                'n_estimators': {
                    'type': 'int',
                    'range': [50, 500],
                    'log_scale': False,
                    'description': 'Number of boosting rounds'
                },
                'learning_rate': {
                    'type': 'float',
                    'range': [0.01, 0.3],
                    'log_scale': True,
                    'description': 'Step size shrinkage'
                },
                'max_depth': {
                    'type': 'int',
                    'range': [3, 10],
                    'log_scale': False,
                    'description': 'Maximum tree depth'
                },
                'subsample': {
                    'type': 'float',
                    'range': [0.5, 1.0],
                    'log_scale': False,
                    'description': 'Subsample ratio'
                }
            },
            'handles_missing': True,
            'handles_categorical': False,
            'min_samples': 100
        },
        'lightgbm': {
            'name': 'LightGBM Regressor',
            'model_class': LGBMRegressor,
            'category': 'gradient_boosting',
            'description': 'Light Gradient Boosting Machine - fast gradient boosting',
            'pros': ['Very fast', 'Memory efficient', 'Handles large datasets'],
            'cons': ['Can overfit small datasets', 'Sensitive to hyperparameters'],
            'use_cases': ['Large datasets', 'Speed critical', 'High-dimensional data'],
            'complexity': 'high',
            'training_time': 'fast',
            'prediction_time': 'very_fast',
            'interpretability': 'low',
            'default_params': {
                'n_estimators': 100,
                'learning_rate': 0.1,
                'max_depth': -1,
                'random_state': 42,
                'verbose': -1
            },
            'tunable_params': {
                'n_estimators': {
                    'type': 'int',
                    'range': [50, 500],
                    'log_scale': False,
                    'description': 'Number of boosting rounds'
                },
                'learning_rate': {
                    'type': 'float',
                    'range': [0.01, 0.3],
                    'log_scale': True,
                    'description': 'Step size shrinkage'
                },
                'num_leaves': {
                    'type': 'int',
                    'range': [20, 150],
                    'log_scale': False,
                    'description': 'Maximum tree leaves'
                },
                'subsample': {
                    'type': 'float',
                    'range': [0.5, 1.0],
                    'log_scale': False,
                    'description': 'Subsample ratio'
                }
            },
            'handles_missing': True,
            'handles_categorical': True,
            'min_samples': 100
        },
        'catboost': {
            'name': 'CatBoost Regressor',
            'model_class': CatBoostRegressor,
            'category': 'gradient_boosting',
            'description': 'Categorical Boosting - handles categorical features automatically',
            'pros': ['Handles categorical features', 'No preprocessing needed', 'High accuracy'],
            'cons': ['Slower training', 'Many hyperparameters', 'Memory intensive'],
            'use_cases': ['Categorical features', 'Mixed data types', 'High accuracy needed'],
            'complexity': 'high',
            'training_time': 'slow',
            'prediction_time': 'fast',
            'interpretability': 'low',
            'default_params': {
                'iterations': 100,
                'learning_rate': 0.1,
                'depth': 6,
                'random_state': 42,
                'verbose': 0
            },
            'tunable_params': {
                'iterations': {
                    'type': 'int',
                    'range': [50, 500],
                    'log_scale': False,
                    'description': 'Number of boosting iterations'
                },
                'learning_rate': {
                    'type': 'float',
                    'range': [0.01, 0.3],
                    'log_scale': True,
                    'description': 'Learning rate'
                },
                'depth': {
                    'type': 'int',
                    'range': [4, 10],
                    'log_scale': False,
                    'description': 'Tree depth'
                }
            },
            'handles_missing': True,
            'handles_categorical': True,
            'min_samples': 100
        },
        'decision_tree': {
            'name': 'Decision Tree Regressor',
            'model_class': DecisionTreeRegressor,
            'category': 'tree_based',
            'description': 'Single decision tree for regression',
            'pros': ['Interpretable', 'Handles non-linearity', 'No feature scaling needed'],
            'cons': ['Prone to overfitting', 'Unstable', 'Biased with imbalanced data'],
            'use_cases': ['Interpretability needed', 'Quick baseline', 'Rule extraction'],
            'complexity': 'low',
            'training_time': 'fast',
            'prediction_time': 'very_fast',
            'interpretability': 'very_high',
            'default_params': {'max_depth': 5, 'random_state': 42},
            'tunable_params': {
                'max_depth': {
                    'type': 'int',
                    'range': [3, 20],
                    'log_scale': False,
                    'description': 'Maximum tree depth'
                },
                'min_samples_split': {
                    'type': 'int',
                    'range': [2, 20],
                    'log_scale': False,
                    'description': 'Minimum samples to split'
                },
                'min_samples_leaf': {
                    'type': 'int',
                    'range': [1, 10],
                    'log_scale': False,
                    'description': 'Minimum samples in leaf'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 20
        },
        'gradient_boosting': {
            'name': 'Gradient Boosting Regressor',
            'model_class': GradientBoostingRegressor,
            'category': 'gradient_boosting',
            'description': 'Sequential ensemble of weak learners',
            'pros': ['High accuracy', 'Handles non-linearity', 'Feature importance'],
            'cons': ['Slow training', 'Can overfit', 'Sensitive to hyperparameters'],
            'use_cases': ['High accuracy needed', 'Structured data', 'Feature importance'],
            'complexity': 'high',
            'training_time': 'slow',
            'prediction_time': 'medium',
            'interpretability': 'low',
            'default_params': {
                'n_estimators': 100,
                'learning_rate': 0.1,
                'max_depth': 3,
                'random_state': 42
            },
            'tunable_params': {
                'n_estimators': {
                    'type': 'int',
                    'range': [50, 500],
                    'log_scale': False,
                    'description': 'Number of boosting stages'
                },
                'learning_rate': {
                    'type': 'float',
                    'range': [0.01, 0.3],
                    'log_scale': True,
                    'description': 'Learning rate'
                },
                'max_depth': {
                    'type': 'int',
                    'range': [3, 10],
                    'log_scale': False,
                    'description': 'Maximum tree depth'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 50
        },
        'extra_trees': {
            'name': 'Extra Trees Regressor',
            'model_class': ExtraTreesRegressor,
            'category': 'tree_based',
            'description': 'Extremely Randomized Trees - more random than Random Forest',
            'pros': ['Faster than RF', 'Reduces variance', 'Good generalization'],
            'cons': ['Can underfit', 'Less interpretable', 'More trees needed'],
            'use_cases': ['Fast training needed', 'Reduce overfitting', 'Ensemble methods'],
            'complexity': 'medium',
            'training_time': 'fast',
            'prediction_time': 'medium',
            'interpretability': 'medium',
            'default_params': {'n_estimators': 100, 'max_depth': None, 'random_state': 42},
            'tunable_params': {
                'n_estimators': {
                    'type': 'int',
                    'range': [50, 500],
                    'log_scale': False,
                    'description': 'Number of trees'
                },
                'max_depth': {
                    'type': 'int',
                    'range': [3, 20],
                    'log_scale': False,
                    'description': 'Maximum tree depth'
                },
                'min_samples_split': {
                    'type': 'int',
                    'range': [2, 20],
                    'log_scale': False,
                    'description': 'Minimum samples to split'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 50
        },
        'svr': {
            'name': 'Support Vector Regressor',
            'model_class': SVR,
            'category': 'svm',
            'description': 'Support Vector Machine for regression',
            'pros': ['Effective in high dimensions', 'Memory efficient', 'Robust to outliers'],
            'cons': ['Slow on large datasets', 'Sensitive to scaling', 'Hard to interpret'],
            'use_cases': ['High-dimensional data', 'Small to medium datasets', 'Outlier robust'],
            'complexity': 'medium',
            'training_time': 'slow',
            'prediction_time': 'medium',
            'interpretability': 'low',
            'default_params': {'kernel': 'rbf', 'C': 1.0},
            'tunable_params': {
                'C': {
                    'type': 'float',
                    'range': [0.1, 100],
                    'log_scale': True,
                    'description': 'Regularization parameter'
                },
                'kernel': {
                    'type': 'categorical',
                    'options': ['linear', 'rbf', 'poly'],
                    'description': 'Kernel type'
                },
                'epsilon': {
                    'type': 'float',
                    'range': [0.01, 1.0],
                    'log_scale': True,
                    'description': 'Epsilon in epsilon-SVR'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 50
        },
        'knn': {
            'name': 'K-Nearest Neighbors Regressor',
            'model_class': KNeighborsRegressor,
            'category': 'neighbors',
            'description': 'Predict based on K nearest neighbors',
            'pros': ['Simple', 'No training phase', 'Non-parametric'],
            'cons': ['Slow prediction', 'Sensitive to scaling', 'Curse of dimensionality'],
            'use_cases': ['Small datasets', 'Non-linear patterns', 'Baseline model'],
            'complexity': 'low',
            'training_time': 'very_fast',
            'prediction_time': 'slow',
            'interpretability': 'medium',
            'default_params': {'n_neighbors': 5},
            'tunable_params': {
                'n_neighbors': {
                    'type': 'int',
                    'range': [3, 20],
                    'log_scale': False,
                    'description': 'Number of neighbors'
                },
                'weights': {
                    'type': 'categorical',
                    'options': ['uniform', 'distance'],
                    'description': 'Weight function'
                },
                'p': {
                    'type': 'int',
                    'range': [1, 2],
                    'log_scale': False,
                    'description': 'Power parameter (1=Manhattan, 2=Euclidean)'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 20
        },
        'mlp': {
            'name': 'Neural Network (MLP) Regressor',
            'model_class': MLPRegressor,
            'category': 'neural_network',
            'description': 'Multi-layer Perceptron neural network',
            'pros': ['Handles complex patterns', 'Non-linear', 'Flexible architecture'],
            'cons': ['Slow training', 'Requires tuning', 'Black box'],
            'use_cases': ['Complex non-linear patterns', 'Large datasets', 'Deep learning alternative'],
            'complexity': 'high',
            'training_time': 'slow',
            'prediction_time': 'fast',
            'interpretability': 'very_low',
            'default_params': {
                'hidden_layer_sizes': (100,),
                'max_iter': 500,
                'random_state': 42,
                'early_stopping': True
            },
            'tunable_params': {
                'hidden_layer_sizes': {
                    'type': 'categorical',
                    'options': [(50,), (100,), (100, 50), (100, 100)],
                    'description': 'Hidden layer architecture'
                },
                'alpha': {
                    'type': 'float',
                    'range': [0.0001, 0.1],
                    'log_scale': True,
                    'description': 'L2 regularization'
                },
                'learning_rate_init': {
                    'type': 'float',
                    'range': [0.001, 0.1],
                    'log_scale': True,
                    'description': 'Initial learning rate'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 100
        },
        'bayesian_ridge': {
            'name': 'Bayesian Ridge Regression',
            'model_class': BayesianRidge,
            'category': 'linear',
            'description': 'Bayesian approach to ridge regression with automatic parameter tuning',
            'pros': ['Automatic regularization', 'Uncertainty estimates', 'No hyperparameter tuning'],
            'cons': ['Slower than Ridge', 'Assumes Gaussian noise', 'Limited to linear'],
            'use_cases': ['Uncertainty quantification', 'Small datasets', 'Automatic regularization'],
            'complexity': 'medium',
            'training_time': 'medium',
            'prediction_time': 'fast',
            'interpretability': 'high',
            'default_params': {},
            'tunable_params': {},
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 10
        },
        'sgd': {
            'name': 'SGD Regressor',
            'model_class': SGDRegressor,
            'category': 'linear',
            'description': 'Stochastic Gradient Descent for large-scale regression',
            'pros': ['Very fast', 'Scalable to large datasets', 'Online learning'],
            'cons': ['Sensitive to scaling', 'Requires tuning', 'Can be unstable'],
            'use_cases': ['Large datasets', 'Online learning', 'Streaming data'],
            'complexity': 'medium',
            'training_time': 'very_fast',
            'prediction_time': 'very_fast',
            'interpretability': 'high',
            'default_params': {'max_iter': 1000, 'random_state': 42},
            'tunable_params': {
                'alpha': {
                    'type': 'float',
                    'range': [0.0001, 0.1],
                    'log_scale': True,
                    'description': 'Regularization strength'
                },
                'penalty': {
                    'type': 'categorical',
                    'options': ['l2', 'l1', 'elasticnet'],
                    'description': 'Regularization type'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 100
        },
        'adaboost': {
            'name': 'AdaBoost Regressor',
            'model_class': AdaBoostRegressor,
            'category': 'ensemble',
            'description': 'Adaptive Boosting - focuses on difficult examples',
            'pros': ['Less prone to overfitting', 'No hyperparameter tuning needed', 'Works with weak learners'],
            'cons': ['Sensitive to outliers', 'Slower than some methods', 'Can underperform on noisy data'],
            'use_cases': ['Weak learners', 'Moderate datasets', 'Ensemble methods'],
            'complexity': 'medium',
            'training_time': 'medium',
            'prediction_time': 'medium',
            'interpretability': 'low',
            'default_params': {'n_estimators': 50, 'random_state': 42},
            'tunable_params': {
                'n_estimators': {
                    'type': 'int',
                    'range': [50, 200],
                    'log_scale': False,
                    'description': 'Number of estimators'
                },
                'learning_rate': {
                    'type': 'float',
                    'range': [0.01, 2.0],
                    'log_scale': True,
                    'description': 'Learning rate'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 50
        },
        'bagging': {
            'name': 'Bagging Regressor',
            'model_class': BaggingRegressor,
            'category': 'ensemble',
            'description': 'Bootstrap Aggregating - reduces variance through averaging',
            'pros': ['Reduces overfitting', 'Parallel training', 'Works with any base estimator'],
            'cons': ['Less interpretable', 'Can be slow', 'May not improve weak models'],
            'use_cases': ['Reduce variance', 'Unstable models', 'Parallel processing'],
            'complexity': 'medium',
            'training_time': 'medium',
            'prediction_time': 'medium',
            'interpretability': 'low',
            'default_params': {'n_estimators': 10, 'random_state': 42},
            'tunable_params': {
                'n_estimators': {
                    'type': 'int',
                    'range': [10, 100],
                    'log_scale': False,
                    'description': 'Number of estimators'
                },
                'max_samples': {
                    'type': 'float',
                    'range': [0.5, 1.0],
                    'log_scale': False,
                    'description': 'Samples to draw for each estimator'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 50
        },
        'hist_gradient_boosting': {
            'name': 'Histogram-Based Gradient Boosting',
            'model_class': HistGradientBoostingRegressor,
            'category': 'gradient_boosting',
            'description': 'Fast gradient boosting using histogram-based algorithm',
            'pros': ['Very fast', 'Handles missing values', 'Memory efficient', 'Native categorical support'],
            'cons': ['Less accurate than XGBoost/LightGBM', 'Fewer hyperparameters'],
            'use_cases': ['Large datasets', 'Speed critical', 'Missing values'],
            'complexity': 'high',
            'training_time': 'fast',
            'prediction_time': 'very_fast',
            'interpretability': 'low',
            'default_params': {'max_iter': 100, 'random_state': 42},
            'tunable_params': {
                'max_iter': {
                    'type': 'int',
                    'range': [50, 500],
                    'log_scale': False,
                    'description': 'Number of boosting iterations'
                },
                'learning_rate': {
                    'type': 'float',
                    'range': [0.01, 0.3],
                    'log_scale': True,
                    'description': 'Learning rate'
                },
                'max_depth': {
                    'type': 'int',
                    'range': [3, 15],
                    'log_scale': False,
                    'description': 'Maximum tree depth'
                }
            },
            'handles_missing': True,
            'handles_categorical': True,
            'min_samples': 100
        },
        'huber': {
            'name': 'Huber Regressor',
            'model_class': HuberRegressor,
            'category': 'linear',
            'description': 'Robust regression using Huber loss (less sensitive to outliers)',
            'pros': ['Robust to outliers', 'Fast', 'Interpretable'],
            'cons': ['Linear only', 'Requires tuning epsilon', 'Limited to simple relationships'],
            'use_cases': ['Outlier-prone data', 'Robust regression', 'Noisy data'],
            'complexity': 'low',
            'training_time': 'fast',
            'prediction_time': 'very_fast',
            'interpretability': 'high',
            'default_params': {},
            'tunable_params': {
                'epsilon': {
                    'type': 'float',
                    'range': [1.0, 2.0],
                    'log_scale': False,
                    'description': 'Outlier threshold'
                },
                'alpha': {
                    'type': 'float',
                    'range': [0.0001, 0.1],
                    'log_scale': True,
                    'description': 'Regularization strength'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 20
        },
        'ransac': {
            'name': 'RANSAC Regressor',
            'model_class': RANSACRegressor,
            'category': 'linear',
            'description': 'Random Sample Consensus - robust to outliers',
            'pros': ['Very robust to outliers', 'Identifies inliers/outliers', 'No outlier removal needed'],
            'cons': ['Slower', 'Non-deterministic', 'May fail with many outliers'],
            'use_cases': ['Heavy outliers', 'Robust fitting', 'Outlier detection'],
            'complexity': 'medium',
            'training_time': 'medium',
            'prediction_time': 'fast',
            'interpretability': 'high',
            'default_params': {'random_state': 42},
            'tunable_params': {
                'min_samples': {
                    'type': 'float',
                    'range': [0.5, 0.99],
                    'log_scale': False,
                    'description': 'Minimum inlier ratio'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 30
        },
        'theilsen': {
            'name': 'Theil-Sen Regressor',
            'model_class': TheilSenRegressor,
            'category': 'linear',
            'description': 'Robust regression using median of slopes',
            'pros': ['Very robust to outliers', 'No hyperparameters', 'Breakdown point ~29%'],
            'cons': ['Very slow on large datasets', 'Only for small data', 'Limited to linear'],
            'use_cases': ['Small datasets with outliers', 'Robust regression', 'No tuning needed'],
            'complexity': 'low',
            'training_time': 'very_slow',
            'prediction_time': 'very_fast',
            'interpretability': 'high',
            'default_params': {'random_state': 42},
            'tunable_params': {},
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 10
        },
        'passive_aggressive': {
            'name': 'Passive Aggressive Regressor',
            'model_class': PassiveAggressiveRegressor,
            'category': 'linear',
            'description': 'Online learning algorithm for large-scale regression',
            'pros': ['Online learning', 'Very fast', 'Scalable'],
            'cons': ['Sensitive to scaling', 'Requires tuning', 'Linear only'],
            'use_cases': ['Online learning', 'Streaming data', 'Large-scale problems'],
            'complexity': 'medium',
            'training_time': 'very_fast',
            'prediction_time': 'very_fast',
            'interpretability': 'high',
            'default_params': {'max_iter': 1000, 'random_state': 42},
            'tunable_params': {
                'C': {
                    'type': 'float',
                    'range': [0.01, 10.0],
                    'log_scale': True,
                    'description': 'Regularization parameter'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 100
        },
        'gaussian_process': {
            'name': 'Gaussian Process Regressor',
            'model_class': GaussianProcessRegressor,
            'category': 'probabilistic',
            'description': 'Non-parametric Bayesian approach with uncertainty estimates',
            'pros': ['Uncertainty quantification', 'Flexible', 'Works with small data'],
            'cons': ['Very slow', 'Memory intensive', 'Not scalable'],
            'use_cases': ['Uncertainty needed', 'Small datasets', 'Bayesian optimization'],
            'complexity': 'high',
            'training_time': 'very_slow',
            'prediction_time': 'slow',
            'interpretability': 'low',
            'default_params': {'random_state': 42},
            'tunable_params': {},
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 10
        }
    },
    'classification': {
        'logistic': {
            'name': 'Logistic Regression',
            'model_class': LogisticRegression,
            'category': 'linear',
            'description': 'Linear model for binary and multiclass classification',
            'pros': ['Fast', 'Interpretable', 'Probabilistic outputs'],
            'cons': ['Assumes linearity', 'Limited to linear boundaries'],
            'use_cases': ['Binary classification', 'Baseline model', 'Probability estimates'],
            'complexity': 'low',
            'training_time': 'very_fast',
            'prediction_time': 'very_fast',
            'interpretability': 'high',
            'default_params': {'max_iter': 1000, 'random_state': 42},
            'tunable_params': {
                'C': {
                    'type': 'float',
                    'range': [0.001, 100],
                    'log_scale': True,
                    'description': 'Inverse regularization strength'
                },
                'penalty': {
                    'type': 'categorical',
                    'options': ['l1', 'l2', 'elasticnet', 'none'],
                    'description': 'Regularization type'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 20
        },
        'random_forest': {
            'name': 'Random Forest Classifier',
            'model_class': RandomForestClassifier,
            'category': 'tree_based',
            'description': 'Ensemble of decision trees for classification',
            'pros': ['Handles non-linearity', 'Feature importance', 'Robust'],
            'cons': ['Can overfit', 'Less interpretable', 'Memory intensive'],
            'use_cases': ['Non-linear classification', 'Feature importance', 'Imbalanced data'],
            'complexity': 'medium',
            'training_time': 'medium',
            'prediction_time': 'medium',
            'interpretability': 'medium',
            'default_params': {'n_estimators': 100, 'max_depth': None, 'random_state': 42},
            'tunable_params': {
                'n_estimators': {
                    'type': 'int',
                    'range': [50, 500],
                    'log_scale': False,
                    'description': 'Number of trees'
                },
                'max_depth': {
                    'type': 'int',
                    'range': [3, 20],
                    'log_scale': False,
                    'description': 'Maximum tree depth'
                },
                'min_samples_split': {
                    'type': 'int',
                    'range': [2, 20],
                    'log_scale': False,
                    'description': 'Minimum samples to split'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 50
        },
        'xgboost': {
            'name': 'XGBoost Classifier',
            'model_class': XGBClassifier,
            'category': 'gradient_boosting',
            'description': 'Extreme Gradient Boosting for classification',
            'pros': ['High accuracy', 'Handles imbalanced data', 'Built-in regularization'],
            'cons': ['Many hyperparameters', 'Can overfit', 'Requires tuning'],
            'use_cases': ['Competitions', 'High accuracy', 'Imbalanced classification'],
            'complexity': 'high',
            'training_time': 'medium',
            'prediction_time': 'fast',
            'interpretability': 'low',
            'default_params': {
                'n_estimators': 100,
                'learning_rate': 0.1,
                'max_depth': 6,
                'random_state': 42,
                'eval_metric': 'logloss'
            },
            'tunable_params': {
                'n_estimators': {
                    'type': 'int',
                    'range': [50, 500],
                    'log_scale': False,
                    'description': 'Number of boosting rounds'
                },
                'learning_rate': {
                    'type': 'float',
                    'range': [0.01, 0.3],
                    'log_scale': True,
                    'description': 'Step size shrinkage'
                },
                'max_depth': {
                    'type': 'int',
                    'range': [3, 10],
                    'log_scale': False,
                    'description': 'Maximum tree depth'
                }
            },
            'handles_missing': True,
            'handles_categorical': False,
            'min_samples': 100
        },
        'lightgbm': {
            'name': 'LightGBM Classifier',
            'model_class': LGBMClassifier,
            'category': 'gradient_boosting',
            'description': 'Light Gradient Boosting for classification',
            'pros': ['Very fast', 'Memory efficient', 'Handles large datasets'],
            'cons': ['Can overfit small datasets', 'Sensitive to hyperparameters'],
            'use_cases': ['Large datasets', 'Speed critical', 'Multiclass problems'],
            'complexity': 'high',
            'training_time': 'fast',
            'prediction_time': 'very_fast',
            'interpretability': 'low',
            'default_params': {
                'n_estimators': 100,
                'learning_rate': 0.1,
                'max_depth': -1,
                'random_state': 42,
                'verbose': -1
            },
            'tunable_params': {
                'n_estimators': {
                    'type': 'int',
                    'range': [50, 500],
                    'log_scale': False,
                    'description': 'Number of boosting rounds'
                },
                'learning_rate': {
                    'type': 'float',
                    'range': [0.01, 0.3],
                    'log_scale': True,
                    'description': 'Step size shrinkage'
                },
                'num_leaves': {
                    'type': 'int',
                    'range': [20, 150],
                    'log_scale': False,
                    'description': 'Maximum tree leaves'
                }
            },
            'handles_missing': True,
            'handles_categorical': True,
            'min_samples': 100
        },
        'svm': {
            'name': 'Support Vector Classifier',
            'model_class': SVC,
            'category': 'svm',
            'description': 'Support Vector Machine for classification',
            'pros': ['Effective in high dimensions', 'Memory efficient', 'Versatile kernels'],
            'cons': ['Slow on large datasets', 'Sensitive to scaling', 'Hard to interpret'],
            'use_cases': ['High-dimensional data', 'Clear margin of separation', 'Small datasets'],
            'complexity': 'medium',
            'training_time': 'slow',
            'prediction_time': 'medium',
            'interpretability': 'low',
            'default_params': {'kernel': 'rbf', 'random_state': 42, 'probability': True},
            'tunable_params': {
                'C': {
                    'type': 'float',
                    'range': [0.1, 100],
                    'log_scale': True,
                    'description': 'Regularization parameter'
                },
                'kernel': {
                    'type': 'categorical',
                    'options': ['linear', 'rbf', 'poly'],
                    'description': 'Kernel type'
                },
                'gamma': {
                    'type': 'categorical',
                    'options': ['scale', 'auto'],
                    'description': 'Kernel coefficient'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 50
        },
        'catboost': {
            'name': 'CatBoost Classifier',
            'model_class': CatBoostClassifier,
            'category': 'gradient_boosting',
            'description': 'Categorical Boosting for classification',
            'pros': ['Handles categorical features', 'High accuracy', 'Built-in overfitting detection'],
            'cons': ['Slower training', 'Memory intensive', 'Many hyperparameters'],
            'use_cases': ['Categorical features', 'Imbalanced data', 'High accuracy needed'],
            'complexity': 'high',
            'training_time': 'slow',
            'prediction_time': 'fast',
            'interpretability': 'low',
            'default_params': {
                'iterations': 100,
                'learning_rate': 0.1,
                'depth': 6,
                'random_state': 42,
                'verbose': 0
            },
            'tunable_params': {
                'iterations': {
                    'type': 'int',
                    'range': [50, 500],
                    'log_scale': False,
                    'description': 'Number of boosting iterations'
                },
                'learning_rate': {
                    'type': 'float',
                    'range': [0.01, 0.3],
                    'log_scale': True,
                    'description': 'Learning rate'
                },
                'depth': {
                    'type': 'int',
                    'range': [4, 10],
                    'log_scale': False,
                    'description': 'Tree depth'
                }
            },
            'handles_missing': True,
            'handles_categorical': True,
            'min_samples': 100
        },
        'decision_tree': {
            'name': 'Decision Tree Classifier',
            'model_class': DecisionTreeClassifier,
            'category': 'tree_based',
            'description': 'Single decision tree for classification',
            'pros': ['Interpretable', 'Handles non-linearity', 'No feature scaling needed'],
            'cons': ['Prone to overfitting', 'Unstable', 'Biased with imbalanced data'],
            'use_cases': ['Interpretability needed', 'Quick baseline', 'Rule extraction'],
            'complexity': 'low',
            'training_time': 'fast',
            'prediction_time': 'very_fast',
            'interpretability': 'very_high',
            'default_params': {'max_depth': 5, 'random_state': 42},
            'tunable_params': {
                'max_depth': {
                    'type': 'int',
                    'range': [3, 20],
                    'log_scale': False,
                    'description': 'Maximum tree depth'
                },
                'min_samples_split': {
                    'type': 'int',
                    'range': [2, 20],
                    'log_scale': False,
                    'description': 'Minimum samples to split'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 20
        },
        'gradient_boosting': {
            'name': 'Gradient Boosting Classifier',
            'model_class': GradientBoostingClassifier,
            'category': 'gradient_boosting',
            'description': 'Sequential ensemble for classification',
            'pros': ['High accuracy', 'Handles non-linearity', 'Feature importance'],
            'cons': ['Slow training', 'Can overfit', 'Sensitive to hyperparameters'],
            'use_cases': ['High accuracy needed', 'Structured data', 'Feature importance'],
            'complexity': 'high',
            'training_time': 'slow',
            'prediction_time': 'medium',
            'interpretability': 'low',
            'default_params': {
                'n_estimators': 100,
                'learning_rate': 0.1,
                'max_depth': 3,
                'random_state': 42
            },
            'tunable_params': {
                'n_estimators': {
                    'type': 'int',
                    'range': [50, 500],
                    'log_scale': False,
                    'description': 'Number of boosting stages'
                },
                'learning_rate': {
                    'type': 'float',
                    'range': [0.01, 0.3],
                    'log_scale': True,
                    'description': 'Learning rate'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 50
        },
        'extra_trees': {
            'name': 'Extra Trees Classifier',
            'model_class': ExtraTreesClassifier,
            'category': 'tree_based',
            'description': 'Extremely Randomized Trees for classification',
            'pros': ['Faster than RF', 'Reduces variance', 'Good generalization'],
            'cons': ['Can underfit', 'Less interpretable', 'More trees needed'],
            'use_cases': ['Fast training needed', 'Reduce overfitting', 'Ensemble methods'],
            'complexity': 'medium',
            'training_time': 'fast',
            'prediction_time': 'medium',
            'interpretability': 'medium',
            'default_params': {'n_estimators': 100, 'max_depth': None, 'random_state': 42},
            'tunable_params': {
                'n_estimators': {
                    'type': 'int',
                    'range': [50, 500],
                    'log_scale': False,
                    'description': 'Number of trees'
                },
                'max_depth': {
                    'type': 'int',
                    'range': [3, 20],
                    'log_scale': False,
                    'description': 'Maximum tree depth'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 50
        },
        'knn': {
            'name': 'K-Nearest Neighbors Classifier',
            'model_class': KNeighborsClassifier,
            'category': 'neighbors',
            'description': 'Classify based on K nearest neighbors',
            'pros': ['Simple', 'No training phase', 'Non-parametric'],
            'cons': ['Slow prediction', 'Sensitive to scaling', 'Curse of dimensionality'],
            'use_cases': ['Small datasets', 'Non-linear boundaries', 'Baseline model'],
            'complexity': 'low',
            'training_time': 'very_fast',
            'prediction_time': 'slow',
            'interpretability': 'medium',
            'default_params': {'n_neighbors': 5},
            'tunable_params': {
                'n_neighbors': {
                    'type': 'int',
                    'range': [3, 20],
                    'log_scale': False,
                    'description': 'Number of neighbors'
                },
                'weights': {
                    'type': 'categorical',
                    'options': ['uniform', 'distance'],
                    'description': 'Weight function'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 20
        },
        'mlp': {
            'name': 'Neural Network (MLP) Classifier',
            'model_class': MLPClassifier,
            'category': 'neural_network',
            'description': 'Multi-layer Perceptron for classification',
            'pros': ['Handles complex patterns', 'Non-linear', 'Flexible architecture'],
            'cons': ['Slow training', 'Requires tuning', 'Black box'],
            'use_cases': ['Complex patterns', 'Large datasets', 'Non-linear boundaries'],
            'complexity': 'high',
            'training_time': 'slow',
            'prediction_time': 'fast',
            'interpretability': 'very_low',
            'default_params': {
                'hidden_layer_sizes': (100,),
                'max_iter': 500,
                'random_state': 42,
                'early_stopping': True
            },
            'tunable_params': {
                'hidden_layer_sizes': {
                    'type': 'categorical',
                    'options': [(50,), (100,), (100, 50)],
                    'description': 'Hidden layer architecture'
                },
                'alpha': {
                    'type': 'float',
                    'range': [0.0001, 0.1],
                    'log_scale': True,
                    'description': 'L2 regularization'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 100
        },
        'gaussian_nb': {
            'name': 'Gaussian Naive Bayes',
            'model_class': GaussianNB,
            'category': 'naive_bayes',
            'description': 'Naive Bayes with Gaussian distribution assumption',
            'pros': ['Very fast', 'Works with small data', 'Probabilistic predictions'],
            'cons': ['Assumes feature independence', 'Assumes Gaussian distribution', 'Can be too simple'],
            'use_cases': ['Text classification', 'Real-time prediction', 'Small datasets'],
            'complexity': 'low',
            'training_time': 'very_fast',
            'prediction_time': 'very_fast',
            'interpretability': 'high',
            'default_params': {},
            'tunable_params': {},
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 10
        },
        'multinomial_nb': {
            'name': 'Multinomial Naive Bayes',
            'model_class': MultinomialNB,
            'category': 'naive_bayes',
            'description': 'Naive Bayes for multinomial distributed data (counts)',
            'pros': ['Very fast', 'Works well with text', 'Handles sparse data'],
            'cons': ['Requires non-negative features', 'Assumes independence', 'Simple model'],
            'use_cases': ['Text classification', 'Document categorization', 'Spam detection'],
            'complexity': 'low',
            'training_time': 'very_fast',
            'prediction_time': 'very_fast',
            'interpretability': 'high',
            'default_params': {},
            'tunable_params': {
                'alpha': {
                    'type': 'float',
                    'range': [0.01, 10.0],
                    'log_scale': True,
                    'description': 'Smoothing parameter'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 10
        },
        'bernoulli_nb': {
            'name': 'Bernoulli Naive Bayes',
            'model_class': BernoulliNB,
            'category': 'naive_bayes',
            'description': 'Naive Bayes for binary/boolean features',
            'pros': ['Very fast', 'Works with binary data', 'Simple and effective'],
            'cons': ['Only for binary features', 'Assumes independence', 'Limited applicability'],
            'use_cases': ['Binary text features', 'Presence/absence data', 'Spam detection'],
            'complexity': 'low',
            'training_time': 'very_fast',
            'prediction_time': 'very_fast',
            'interpretability': 'high',
            'default_params': {},
            'tunable_params': {
                'alpha': {
                    'type': 'float',
                    'range': [0.01, 10.0],
                    'log_scale': True,
                    'description': 'Smoothing parameter'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 10
        },
        'sgd': {
            'name': 'SGD Classifier',
            'model_class': SGDClassifier,
            'category': 'linear',
            'description': 'Stochastic Gradient Descent for large-scale classification',
            'pros': ['Very fast', 'Scalable', 'Online learning'],
            'cons': ['Sensitive to scaling', 'Requires tuning', 'Can be unstable'],
            'use_cases': ['Large datasets', 'Online learning', 'Text classification'],
            'complexity': 'medium',
            'training_time': 'very_fast',
            'prediction_time': 'very_fast',
            'interpretability': 'high',
            'default_params': {'max_iter': 1000, 'random_state': 42},
            'tunable_params': {
                'alpha': {
                    'type': 'float',
                    'range': [0.0001, 0.1],
                    'log_scale': True,
                    'description': 'Regularization strength'
                },
                'penalty': {
                    'type': 'categorical',
                    'options': ['l2', 'l1', 'elasticnet'],
                    'description': 'Regularization type'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 100
        },
        'adaboost': {
            'name': 'AdaBoost Classifier',
            'model_class': AdaBoostClassifier,
            'category': 'ensemble',
            'description': 'Adaptive Boosting for classification',
            'pros': ['Less prone to overfitting', 'Works with weak learners', 'No hyperparameter tuning needed'],
            'cons': ['Sensitive to outliers', 'Slower training', 'Can underperform on noisy data'],
            'use_cases': ['Weak learners', 'Binary classification', 'Ensemble methods'],
            'complexity': 'medium',
            'training_time': 'medium',
            'prediction_time': 'medium',
            'interpretability': 'low',
            'default_params': {'n_estimators': 50, 'random_state': 42},
            'tunable_params': {
                'n_estimators': {
                    'type': 'int',
                    'range': [50, 200],
                    'log_scale': False,
                    'description': 'Number of estimators'
                },
                'learning_rate': {
                    'type': 'float',
                    'range': [0.01, 2.0],
                    'log_scale': True,
                    'description': 'Learning rate'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 50
        },
        'bagging': {
            'name': 'Bagging Classifier',
            'model_class': BaggingClassifier,
            'category': 'ensemble',
            'description': 'Bootstrap Aggregating for classification',
            'pros': ['Reduces overfitting', 'Parallel training', 'Works with any base estimator'],
            'cons': ['Less interpretable', 'Can be slow', 'May not improve weak models'],
            'use_cases': ['Reduce variance', 'Unstable models', 'Parallel processing'],
            'complexity': 'medium',
            'training_time': 'medium',
            'prediction_time': 'medium',
            'interpretability': 'low',
            'default_params': {'n_estimators': 10, 'random_state': 42},
            'tunable_params': {
                'n_estimators': {
                    'type': 'int',
                    'range': [10, 100],
                    'log_scale': False,
                    'description': 'Number of estimators'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 50
        }
    },
    'clustering': {
        'kmeans': {
            'name': 'K-Means Clustering',
            'model_class': KMeans,
            'category': 'centroid_based',
            'description': 'Partition data into K clusters by minimizing within-cluster variance',
            'pros': ['Fast', 'Scalable', 'Simple to understand'],
            'cons': ['Requires K specification', 'Sensitive to initialization', 'Assumes spherical clusters'],
            'use_cases': ['Customer segmentation', 'Image compression', 'Data exploration'],
            'complexity': 'low',
            'training_time': 'fast',
            'prediction_time': 'very_fast',
            'interpretability': 'high',
            'default_params': {'n_clusters': 3, 'random_state': 42, 'n_init': 10},
            'tunable_params': {
                'n_clusters': {
                    'type': 'int',
                    'range': [2, 20],
                    'log_scale': False,
                    'description': 'Number of clusters'
                },
                'max_iter': {
                    'type': 'int',
                    'range': [100, 500],
                    'log_scale': False,
                    'description': 'Maximum iterations'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 10
        },
        'dbscan': {
            'name': 'DBSCAN',
            'model_class': DBSCAN,
            'category': 'density_based',
            'description': 'Density-Based Spatial Clustering - finds arbitrary shaped clusters',
            'pros': ['No need to specify K', 'Finds outliers', 'Arbitrary cluster shapes'],
            'cons': ['Sensitive to parameters', 'Struggles with varying densities', 'Not deterministic'],
            'use_cases': ['Anomaly detection', 'Spatial data', 'Arbitrary cluster shapes'],
            'complexity': 'medium',
            'training_time': 'medium',
            'prediction_time': 'fast',
            'interpretability': 'medium',
            'default_params': {'eps': 0.5, 'min_samples': 5},
            'tunable_params': {
                'eps': {
                    'type': 'float',
                    'range': [0.1, 5.0],
                    'log_scale': False,
                    'description': 'Maximum distance between samples'
                },
                'min_samples': {
                    'type': 'int',
                    'range': [2, 20],
                    'log_scale': False,
                    'description': 'Minimum samples in neighborhood'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 20
        },
        'hierarchical': {
            'name': 'Hierarchical Clustering',
            'model_class': AgglomerativeClustering,
            'category': 'hierarchical',
            'description': 'Build hierarchy of clusters using bottom-up approach',
            'pros': ['No need to specify K upfront', 'Dendrogram visualization', 'Deterministic'],
            'cons': ['Slow on large datasets', 'Cannot undo merges', 'Memory intensive'],
            'use_cases': ['Taxonomy creation', 'Small to medium datasets', 'Dendrogram analysis'],
            'complexity': 'medium',
            'training_time': 'slow',
            'prediction_time': 'fast',
            'interpretability': 'high',
            'default_params': {'n_clusters': 3, 'linkage': 'ward'},
            'tunable_params': {
                'n_clusters': {
                    'type': 'int',
                    'range': [2, 20],
                    'log_scale': False,
                    'description': 'Number of clusters'
                },
                'linkage': {
                    'type': 'categorical',
                    'options': ['ward', 'complete', 'average', 'single'],
                    'description': 'Linkage criterion'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 10
        },
        'gmm': {
            'name': 'Gaussian Mixture Model',
            'model_class': GaussianMixture,
            'category': 'probabilistic',
            'description': 'Probabilistic model assuming data comes from mixture of Gaussians',
            'pros': ['Soft clustering', 'Probability estimates', 'Flexible cluster shapes'],
            'cons': ['Sensitive to initialization', 'Assumes Gaussian distributions', 'Can be slow'],
            'use_cases': ['Soft clustering', 'Probability estimates', 'Overlapping clusters'],
            'complexity': 'medium',
            'training_time': 'medium',
            'prediction_time': 'fast',
            'interpretability': 'medium',
            'default_params': {'n_components': 3, 'random_state': 42},
            'tunable_params': {
                'n_components': {
                    'type': 'int',
                    'range': [2, 20],
                    'log_scale': False,
                    'description': 'Number of mixture components'
                },
                'covariance_type': {
                    'type': 'categorical',
                    'options': ['full', 'tied', 'diag', 'spherical'],
                    'description': 'Covariance type'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 20
        },
        'optics': {
            'name': 'OPTICS',
            'model_class': OPTICS,
            'category': 'density_based',
            'description': 'Ordering Points To Identify Clustering Structure - improved DBSCAN',
            'pros': ['No need to specify K', 'Handles varying densities', 'Finds outliers'],
            'cons': ['Slower than DBSCAN', 'Complex parameters', 'Memory intensive'],
            'use_cases': ['Varying density clusters', 'Hierarchical density', 'Outlier detection'],
            'complexity': 'high',
            'training_time': 'slow',
            'prediction_time': 'medium',
            'interpretability': 'medium',
            'default_params': {'min_samples': 5},
            'tunable_params': {
                'min_samples': {
                    'type': 'int',
                    'range': [2, 20],
                    'log_scale': False,
                    'description': 'Minimum samples in neighborhood'
                },
                'max_eps': {
                    'type': 'float',
                    'range': [0.5, 10.0],
                    'log_scale': False,
                    'description': 'Maximum distance between samples'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 20
        },
        'spectral': {
            'name': 'Spectral Clustering',
            'model_class': SpectralClustering,
            'category': 'graph_based',
            'description': 'Uses eigenvalues of similarity matrix for dimensionality reduction',
            'pros': ['Handles non-convex clusters', 'Works with similarity matrix', 'Effective for complex shapes'],
            'cons': ['Slow on large datasets', 'Requires K specification', 'Memory intensive'],
            'use_cases': ['Non-convex clusters', 'Image segmentation', 'Graph clustering'],
            'complexity': 'high',
            'training_time': 'slow',
            'prediction_time': 'n/a',
            'interpretability': 'low',
            'default_params': {'n_clusters': 3, 'random_state': 42},
            'tunable_params': {
                'n_clusters': {
                    'type': 'int',
                    'range': [2, 20],
                    'log_scale': False,
                    'description': 'Number of clusters'
                },
                'affinity': {
                    'type': 'categorical',
                    'options': ['nearest_neighbors', 'rbf'],
                    'description': 'Affinity kernel'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 20
        },
        'affinity_propagation': {
            'name': 'Affinity Propagation',
            'model_class': AffinityPropagation,
            'category': 'message_passing',
            'description': 'Finds exemplars by passing messages between data points',
            'pros': ['No need to specify K', 'Finds exemplars', 'Works with similarity matrix'],
            'cons': ['Very slow', 'Memory intensive', 'Sensitive to parameters'],
            'use_cases': ['Unknown number of clusters', 'Finding exemplars', 'Small datasets'],
            'complexity': 'high',
            'training_time': 'very_slow',
            'prediction_time': 'fast',
            'interpretability': 'medium',
            'default_params': {'random_state': 42},
            'tunable_params': {
                'damping': {
                    'type': 'float',
                    'range': [0.5, 0.9],
                    'log_scale': False,
                    'description': 'Damping factor'
                },
                'preference': {
                    'type': 'float',
                    'range': [-100, 0],
                    'log_scale': False,
                    'description': 'Preference for exemplars'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 10
        },
        'mean_shift': {
            'name': 'Mean Shift',
            'model_class': MeanShift,
            'category': 'centroid_based',
            'description': 'Finds clusters by shifting points towards mode of density',
            'pros': ['No need to specify K', 'Finds arbitrary shapes', 'Single parameter'],
            'cons': ['Very slow', 'Sensitive to bandwidth', 'Not scalable'],
            'use_cases': ['Unknown number of clusters', 'Image segmentation', 'Small datasets'],
            'complexity': 'high',
            'training_time': 'very_slow',
            'prediction_time': 'slow',
            'interpretability': 'medium',
            'default_params': {},
            'tunable_params': {
                'bandwidth': {
                    'type': 'float',
                    'range': [0.5, 5.0],
                    'log_scale': False,
                    'description': 'Bandwidth parameter'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 20
        },
        'birch': {
            'name': 'BIRCH',
            'model_class': Birch,
            'category': 'hierarchical',
            'description': 'Balanced Iterative Reducing and Clustering using Hierarchies',
            'pros': ['Very fast', 'Memory efficient', 'Handles large datasets'],
            'cons': ['Sensitive to order', 'Assumes spherical clusters', 'Limited to numeric data'],
            'use_cases': ['Large datasets', 'Online learning', 'Memory constraints'],
            'complexity': 'medium',
            'training_time': 'fast',
            'prediction_time': 'very_fast',
            'interpretability': 'medium',
            'default_params': {'n_clusters': 3},
            'tunable_params': {
                'n_clusters': {
                    'type': 'int',
                    'range': [2, 20],
                    'log_scale': False,
                    'description': 'Number of clusters'
                },
                'threshold': {
                    'type': 'float',
                    'range': [0.1, 1.0],
                    'log_scale': False,
                    'description': 'Threshold for subcluster radius'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 50
        }
    },
    'dimensionality_reduction': {
        'pca': {
            'name': 'Principal Component Analysis',
            'model_class': PCA,
            'category': 'linear',
            'description': 'Linear dimensionality reduction using SVD',
            'pros': ['Fast', 'Interpretable', 'Preserves variance'],
            'cons': ['Linear only', 'Sensitive to scaling', 'Loses interpretability'],
            'use_cases': ['Feature reduction', 'Visualization', 'Noise reduction'],
            'complexity': 'low',
            'training_time': 'fast',
            'prediction_time': 'very_fast',
            'interpretability': 'medium',
            'default_params': {'n_components': 2, 'random_state': 42},
            'tunable_params': {
                'n_components': {
                    'type': 'int',
                    'range': [2, 10],
                    'log_scale': False,
                    'description': 'Number of components'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 10
        },
        'tsne': {
            'name': 't-SNE',
            'model_class': TSNE,
            'category': 'non_linear',
            'description': 't-Distributed Stochastic Neighbor Embedding for visualization',
            'pros': ['Excellent visualization', 'Preserves local structure', 'Non-linear'],
            'cons': ['Slow', 'Non-deterministic', 'Cannot transform new data'],
            'use_cases': ['2D/3D visualization', 'Cluster exploration', 'Pattern discovery'],
            'complexity': 'high',
            'training_time': 'very_slow',
            'prediction_time': 'n/a',
            'interpretability': 'low',
            'default_params': {'n_components': 2, 'random_state': 42, 'perplexity': 30},
            'tunable_params': {
                'perplexity': {
                    'type': 'int',
                    'range': [5, 50],
                    'log_scale': False,
                    'description': 'Balance between local and global structure'
                },
                'learning_rate': {
                    'type': 'float',
                    'range': [10, 1000],
                    'log_scale': True,
                    'description': 'Learning rate'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 30
        },
        'isomap': {
            'name': 'Isomap',
            'model_class': Isomap,
            'category': 'non_linear',
            'description': 'Isometric Mapping - preserves geodesic distances',
            'pros': ['Preserves global structure', 'Non-linear', 'Can transform new data'],
            'cons': ['Sensitive to noise', 'Slow on large datasets', 'Requires connected graph'],
            'use_cases': ['Manifold learning', 'Non-linear dimensionality reduction', 'Visualization'],
            'complexity': 'high',
            'training_time': 'slow',
            'prediction_time': 'fast',
            'interpretability': 'low',
            'default_params': {'n_components': 2, 'n_neighbors': 5},
            'tunable_params': {
                'n_neighbors': {
                    'type': 'int',
                    'range': [5, 30],
                    'log_scale': False,
                    'description': 'Number of neighbors'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 30
        },
        'lle': {
            'name': 'Locally Linear Embedding',
            'model_class': LocallyLinearEmbedding,
            'category': 'non_linear',
            'description': 'Preserves local linear structure in lower dimensions',
            'pros': ['Preserves local structure', 'Non-linear', 'Good for manifolds'],
            'cons': ['Sensitive to noise', 'Slow', 'Requires careful parameter tuning'],
            'use_cases': ['Manifold learning', 'Non-linear data', 'Visualization'],
            'complexity': 'high',
            'training_time': 'slow',
            'prediction_time': 'n/a',
            'interpretability': 'low',
            'default_params': {'n_components': 2, 'n_neighbors': 5, 'random_state': 42},
            'tunable_params': {
                'n_neighbors': {
                    'type': 'int',
                    'range': [5, 30],
                    'log_scale': False,
                    'description': 'Number of neighbors'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 30
        },
        'mds': {
            'name': 'Multidimensional Scaling',
            'model_class': MDS,
            'category': 'linear',
            'description': 'Preserves pairwise distances between points',
            'pros': ['Preserves distances', 'Interpretable', 'Works with distance matrix'],
            'cons': ['Very slow', 'Memory intensive', 'Sensitive to outliers'],
            'use_cases': ['Distance preservation', 'Visualization', 'Small datasets'],
            'complexity': 'high',
            'training_time': 'very_slow',
            'prediction_time': 'n/a',
            'interpretability': 'medium',
            'default_params': {'n_components': 2, 'random_state': 42},
            'tunable_params': {
                'metric': {
                    'type': 'categorical',
                    'options': [True, False],
                    'description': 'Metric or non-metric MDS'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 20
        },
        'truncated_svd': {
            'name': 'Truncated SVD (LSA)',
            'model_class': TruncatedSVD,
            'category': 'linear',
            'description': 'Singular Value Decomposition for sparse data',
            'pros': ['Works with sparse data', 'Fast', 'Deterministic'],
            'cons': ['Linear only', 'Sensitive to scaling', 'May lose information'],
            'use_cases': ['Text data (LSA)', 'Sparse matrices', 'Feature reduction'],
            'complexity': 'low',
            'training_time': 'fast',
            'prediction_time': 'very_fast',
            'interpretability': 'medium',
            'default_params': {'n_components': 2, 'random_state': 42},
            'tunable_params': {
                'n_components': {
                    'type': 'int',
                    'range': [2, 50],
                    'log_scale': False,
                    'description': 'Number of components'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 10
        },
        'factor_analysis': {
            'name': 'Factor Analysis',
            'model_class': FactorAnalysis,
            'category': 'linear',
            'description': 'Identifies latent factors explaining correlations',
            'pros': ['Interpretable factors', 'Handles noise', 'Probabilistic model'],
            'cons': ['Assumes Gaussian', 'Slower than PCA', 'Requires tuning'],
            'use_cases': ['Latent factor discovery', 'Psychology/social science', 'Feature extraction'],
            'complexity': 'medium',
            'training_time': 'medium',
            'prediction_time': 'fast',
            'interpretability': 'high',
            'default_params': {'n_components': 2, 'random_state': 42},
            'tunable_params': {
                'n_components': {
                    'type': 'int',
                    'range': [2, 20],
                    'log_scale': False,
                    'description': 'Number of factors'
                }
            },
            'handles_missing': False,
            'handles_categorical': False,
            'min_samples': 30
        }
    }
}

# Add UMAP if available
if UMAP_AVAILABLE:
    MODEL_REGISTRY['dimensionality_reduction']['umap'] = {
        'name': 'UMAP',
        'model_class': UMAP,
        'category': 'non_linear',
        'description': 'Uniform Manifold Approximation and Projection - fast t-SNE alternative',
        'pros': ['Faster than t-SNE', 'Preserves global structure', 'Can transform new data'],
        'cons': ['Requires installation', 'Stochastic', 'Complex parameters'],
        'use_cases': ['Large dataset visualization', 'Cluster discovery', 'Fast dimensionality reduction'],
        'complexity': 'high',
        'training_time': 'medium',
        'prediction_time': 'fast',
        'interpretability': 'low',
        'default_params': {'n_components': 2, 'random_state': 42},
        'tunable_params': {
            'n_neighbors': {
                'type': 'int',
                'range': [5, 50],
                'log_scale': False,
                'description': 'Number of neighbors'
            },
            'min_dist': {
                'type': 'float',
                'range': [0.0, 0.99],
                'log_scale': False,
                'description': 'Minimum distance between points'
            }
        },
        'handles_missing': False,
        'handles_categorical': False,
        'min_samples': 30
    }


def get_all_task_types():
    """Get all available task types."""
    return list(MODEL_REGISTRY.keys())


def get_models_by_task(task_type: str):
    """Get all models for a specific task type."""
    return MODEL_REGISTRY.get(task_type, {})


def get_model_info(task_type: str, model_key: str):
    """Get complete information about a specific model."""
    return MODEL_REGISTRY.get(task_type, {}).get(model_key, None)


def get_model_categories(task_type: str):
    """Get unique categories for a task type."""
    models = get_models_by_task(task_type)
    categories = set()
    for model_info in models.values():
        categories.add(model_info['category'])
    return sorted(list(categories))



def recommend_models_for_data(df, target_column=None, task_type=None):
    """
    AI-powered model recommendation based on data characteristics.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        The dataset to analyze
    target_column : str, optional
        Target variable name (for supervised learning)
    task_type : str, optional
        Force a specific task type ('regression', 'classification', 'clustering', 'dimensionality_reduction')
    
    Returns:
    --------
    dict : Recommendations with scores and reasoning
    """
    import pandas as pd
    import numpy as np
    
    recommendations = {
        'suggested_task': None,
        'task_confidence': 0.0,
        'recommended_models': [],
        'data_characteristics': {},
        'warnings': [],
        'tips': []
    }
    
    # Analyze data characteristics
    n_samples = len(df)
    n_features = len(df.select_dtypes(include=[np.number]).columns)
    n_categorical = len(df.select_dtypes(include=['object', 'category']).columns)
    missing_pct = (df.isnull().sum().sum() / (df.shape[0] * df.shape[1])) * 100
    
    recommendations['data_characteristics'] = {
        'n_samples': n_samples,
        'n_numeric_features': n_features,
        'n_categorical_features': n_categorical,
        'missing_percentage': round(missing_pct, 2),
        'memory_mb': round(df.memory_usage(deep=True).sum() / 1024**2, 2)
    }
    
    # Determine task type if not specified
    if task_type is None and target_column is not None:
        # Check if target is numeric or categorical
        if df[target_column].dtype in [np.float64, np.float32, np.int64, np.int32]:
            n_unique = df[target_column].nunique()
            if n_unique > 20:
                task_type = 'regression'
                recommendations['suggested_task'] = 'regression'
                recommendations['task_confidence'] = 0.9
            else:
                task_type = 'classification'
                recommendations['suggested_task'] = 'classification'
                recommendations['task_confidence'] = 0.8
        else:
            task_type = 'classification'
            recommendations['suggested_task'] = 'classification'
            recommendations['task_confidence'] = 0.95
    elif task_type is None:
        # No target - suggest unsupervised
        if n_features >= 10:
            task_type = 'dimensionality_reduction'
            recommendations['suggested_task'] = 'dimensionality_reduction'
            recommendations['task_confidence'] = 0.7
        else:
            task_type = 'clustering'
            recommendations['suggested_task'] = 'clustering'
            recommendations['task_confidence'] = 0.7
    
    # Get available models for task
    available_models = get_models_by_task(task_type)
    
    # Score each model based on data characteristics
    model_scores = []
    
    for model_key, model_info in available_models.items():
        score = 50  # Base score
        reasons = []
        
        # Sample size considerations
        if n_samples < model_info['min_samples']:
            score -= 30
            reasons.append(f"⚠️ Dataset too small (need {model_info['min_samples']}+ samples)")
        elif n_samples < 100:
            if model_info['training_time'] == 'very_fast':
                score += 15
                reasons.append("✅ Fast training good for small data")
        elif n_samples < 1000:
            if model_info['training_time'] in ['fast', 'very_fast']:
                score += 10
        elif n_samples < 10000:
            if model_info['training_time'] in ['medium', 'fast', 'very_fast']:
                score += 5
        else:
            # Large dataset
            if model_info['training_time'] in ['very_slow', 'slow']:
                score -= 20
                reasons.append("⚠️ Slow training on large datasets")
            if 'Scalable' in ' '.join(model_info['pros']):
                score += 15
                reasons.append("✅ Scalable to large datasets")
        
        # Feature count considerations
        if n_features > 50:
            if 'high dimensions' in model_info['description'].lower() or 'high-dimensional' in ' '.join(model_info['use_cases']).lower():
                score += 15
                reasons.append("✅ Handles high-dimensional data well")
            if model_info['category'] == 'linear':
                score -= 10
        
        # Missing values
        if missing_pct > 0:
            if model_info['handles_missing']:
                score += 20
                reasons.append("✅ Handles missing values automatically")
            else:
                score -= 10
                reasons.append("⚠️ Requires handling missing values first")
        
        # Categorical features
        if n_categorical > 0 and task_type in ['regression', 'classification']:
            if model_info['handles_categorical']:
                score += 15
                reasons.append("✅ Handles categorical features")
            else:
                score -= 5
        
        # Interpretability bonus for small datasets
        if n_samples < 500:
            if model_info['interpretability'] in ['high', 'very_high']:
                score += 10
                reasons.append("✅ Interpretable (good for small data)")
        
        # Complexity considerations
        if n_samples < 200:
            if model_info['complexity'] == 'low':
                score += 10
                reasons.append("✅ Simple model good for small data")
            elif model_info['complexity'] == 'high':
                score -= 15
                reasons.append("⚠️ Complex model may overfit small data")
        
        # Category-specific bonuses
        if task_type == 'regression':
            if model_info['category'] == 'gradient_boosting' and n_samples > 500:
                score += 10
                reasons.append("✅ Gradient boosting excellent for regression")
        elif task_type == 'classification':
            if model_info['category'] == 'gradient_boosting' and n_samples > 500:
                score += 10
                reasons.append("✅ Gradient boosting excellent for classification")
            if model_info['category'] == 'naive_bayes' and n_features > 20:
                score += 5
                reasons.append("✅ Naive Bayes works well with many features")
        
        # Performance considerations
        if model_info['category'] in ['gradient_boosting', 'ensemble']:
            score += 5
            reasons.append("✅ Ensemble methods typically perform well")
        
        model_scores.append({
            'model_key': model_key,
            'model_name': model_info['name'],
            'score': max(0, min(100, score)),  # Clamp between 0-100
            'category': model_info['category'],
            'complexity': model_info['complexity'],
            'training_time': model_info['training_time'],
            'reasons': reasons[:3]  # Top 3 reasons
        })
    
    # Sort by score
    model_scores.sort(key=lambda x: x['score'], reverse=True)
    
    # Top 5 recommendations
    recommendations['recommended_models'] = model_scores[:5]
    
    # Add warnings
    if missing_pct > 10:
        recommendations['warnings'].append(f"⚠️ High missing data ({missing_pct:.1f}%) - consider imputation")
    if n_samples < 100:
        recommendations['warnings'].append("⚠️ Small dataset - results may not be reliable")
    if n_features > n_samples:
        recommendations['warnings'].append("⚠️ More features than samples - risk of overfitting")
    if n_categorical > n_features:
        recommendations['warnings'].append("⚠️ Mostly categorical data - consider encoding strategies")
    
    # Add tips
    if task_type in ['regression', 'classification']:
        recommendations['tips'].append("💡 Try AutoML to compare all models automatically")
        if n_samples > 1000:
            recommendations['tips'].append("💡 Consider ensemble methods for best performance")
    if task_type == 'clustering':
        recommendations['tips'].append("💡 Try multiple algorithms as clustering is subjective")
        recommendations['tips'].append("💡 Use elbow method or silhouette score to find optimal K")
    if task_type == 'dimensionality_reduction':
        recommendations['tips'].append("💡 Start with PCA for speed, use t-SNE/UMAP for visualization")
        recommendations['tips'].append("💡 Reduce to 2-3 dimensions for visualization")
    
    return recommendations
