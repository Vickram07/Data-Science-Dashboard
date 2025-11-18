"""ML Model Evaluation - Comprehensive metrics and visualizations."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, precision_recall_curve,
    confusion_matrix, classification_report
)
from sklearn.model_selection import learning_curve, validation_curve


class ModelEvaluator:
    """Evaluate ML models with comprehensive metrics and visualizations."""
    
    def __init__(self):
        self.metrics = {}
        self.plots = {}
    
    def evaluate_regression(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_train_true: Optional[np.ndarray] = None,
        y_train_pred: Optional[np.ndarray] = None
    ) -> Dict:
        """
        Comprehensive regression evaluation.
        
        Args:
            y_true: True test values
            y_pred: Predicted test values
            y_train_true: True training values (optional)
            y_train_pred: Predicted training values (optional)
            
        Returns:
            Dictionary with all metrics
        """
        metrics = {}
        
        # Basic metrics
        metrics['r2'] = float(r2_score(y_true, y_pred))
        metrics['rmse'] = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        metrics['mae'] = float(mean_absolute_error(y_true, y_pred))
        metrics['mse'] = float(mean_squared_error(y_true, y_pred))
        
        # Adjusted R²
        n = len(y_true)
        p = 1  # Assuming we don't know number of features
        metrics['adjusted_r2'] = float(1 - (1 - metrics['r2']) * (n - 1) / (n - p - 1))
        
        # MAPE (Mean Absolute Percentage Error)
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10))) * 100
        metrics['mape'] = float(mape)
        
        # Residuals
        residuals = y_true - y_pred
        metrics['mean_residual'] = float(np.mean(residuals))
        metrics['std_residual'] = float(np.std(residuals))
        
        # Training metrics if provided
        if y_train_true is not None and y_train_pred is not None:
            metrics['train_r2'] = float(r2_score(y_train_true, y_train_pred))
            metrics['train_rmse'] = float(np.sqrt(mean_squared_error(y_train_true, y_train_pred)))
            
            # Overfitting indicator
            metrics['overfit_score'] = float(metrics['train_r2'] - metrics['r2'])
        
        self.metrics['regression'] = metrics
        return metrics
    
    def evaluate_classification(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        average: str = 'weighted'
    ) -> Dict:
        """
        Comprehensive classification evaluation.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Prediction probabilities (optional)
            average: Averaging method for multiclass
            
        Returns:
            Dictionary with all metrics
        """
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = float(accuracy_score(y_true, y_pred))
        metrics['precision'] = float(precision_score(y_true, y_pred, average=average, zero_division=0))
        metrics['recall'] = float(recall_score(y_true, y_pred, average=average, zero_division=0))
        metrics['f1'] = float(f1_score(y_true, y_pred, average=average, zero_division=0))
        
        # AUC for binary classification
        if y_proba is not None and len(np.unique(y_true)) == 2:
            try:
                metrics['auc'] = float(roc_auc_score(y_true, y_proba[:, 1]))
            except:
                pass
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        metrics['confusion_matrix'] = cm.tolist()
        
        # Per-class metrics
        report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        metrics['per_class_metrics'] = report
        
        self.metrics['classification'] = metrics
        return metrics
    
    def create_residual_plot(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        title: str = "Residual Plot"
    ) -> go.Figure:
        """Create residual plot for regression."""
        residuals = y_true - y_pred
        
        fig = go.Figure()
        
        # Scatter plot
        fig.add_trace(go.Scatter(
            x=y_pred,
            y=residuals,
            mode='markers',
            name='Residuals',
            marker=dict(color='blue', opacity=0.6)
        ))
        
        # Zero line
        fig.add_hline(y=0, line_dash="dash", line_color="red")
        
        fig.update_layout(
            title=title,
            xaxis_title="Predicted Values",
            yaxis_title="Residuals",
            template='plotly_white',
            hovermode='closest'
        )
        
        return fig
    
    def create_prediction_plot(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        title: str = "Predicted vs Actual"
    ) -> go.Figure:
        """Create predicted vs actual plot for regression."""
        fig = go.Figure()
        
        # Scatter plot
        fig.add_trace(go.Scatter(
            x=y_true,
            y=y_pred,
            mode='markers',
            name='Predictions',
            marker=dict(color='blue', opacity=0.6)
        ))
        
        # Perfect prediction line
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        fig.add_trace(go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode='lines',
            name='Perfect Prediction',
            line=dict(color='red', dash='dash')
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Actual Values",
            yaxis_title="Predicted Values",
            template='plotly_white',
            hovermode='closest'
        )
        
        return fig
    
    def create_confusion_matrix_plot(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        labels: Optional[List] = None,
        title: str = "Confusion Matrix"
    ) -> go.Figure:
        """Create interactive confusion matrix heatmap."""
        cm = confusion_matrix(y_true, y_pred)
        
        if labels is None:
            labels = [str(i) for i in range(len(cm))]
        
        # Normalize
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        fig = go.Figure(data=go.Heatmap(
            z=cm_normalized,
            x=labels,
            y=labels,
            colorscale='Blues',
            text=cm,
            texttemplate='%{text}',
            textfont={"size": 16},
            hovertemplate='True: %{y}<br>Pred: %{x}<br>Count: %{text}<br>Rate: %{z:.2%}<extra></extra>'
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Predicted Label",
            yaxis_title="True Label",
            template='plotly_white'
        )
        
        return fig
    
    def create_roc_curve_plot(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        title: str = "ROC Curve"
    ) -> go.Figure:
        """Create ROC curve for binary classification."""
        fpr, tpr, thresholds = roc_curve(y_true, y_proba[:, 1])
        auc = roc_auc_score(y_true, y_proba[:, 1])
        
        fig = go.Figure()
        
        # ROC curve
        fig.add_trace(go.Scatter(
            x=fpr,
            y=tpr,
            mode='lines',
            name=f'ROC (AUC = {auc:.3f})',
            line=dict(color='blue', width=2)
        ))
        
        # Random classifier line
        fig.add_trace(go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode='lines',
            name='Random Classifier',
            line=dict(color='red', dash='dash')
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            template='plotly_white',
            hovermode='closest'
        )
        
        return fig
    
    def create_precision_recall_curve_plot(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        title: str = "Precision-Recall Curve"
    ) -> go.Figure:
        """Create precision-recall curve."""
        precision, recall, thresholds = precision_recall_curve(y_true, y_proba[:, 1])
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=recall,
            y=precision,
            mode='lines',
            name='PR Curve',
            line=dict(color='blue', width=2),
            fill='tozeroy'
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Recall",
            yaxis_title="Precision",
            template='plotly_white',
            hovermode='closest'
        )
        
        return fig
    
    def create_learning_curve_plot(
        self,
        model,
        X: np.ndarray,
        y: np.ndarray,
        cv: int = 5,
        title: str = "Learning Curve"
    ) -> go.Figure:
        """Create learning curve to diagnose bias/variance."""
        train_sizes, train_scores, val_scores = learning_curve(
            model, X, y, cv=cv, n_jobs=-1,
            train_sizes=np.linspace(0.1, 1.0, 10),
            scoring='r2' if hasattr(model, 'predict') else 'accuracy'
        )
        
        train_mean = train_scores.mean(axis=1)
        train_std = train_scores.std(axis=1)
        val_mean = val_scores.mean(axis=1)
        val_std = val_scores.std(axis=1)
        
        fig = go.Figure()
        
        # Training score
        fig.add_trace(go.Scatter(
            x=train_sizes,
            y=train_mean,
            mode='lines+markers',
            name='Training Score',
            line=dict(color='blue'),
            error_y=dict(type='data', array=train_std, visible=True)
        ))
        
        # Validation score
        fig.add_trace(go.Scatter(
            x=train_sizes,
            y=val_mean,
            mode='lines+markers',
            name='Validation Score',
            line=dict(color='red'),
            error_y=dict(type='data', array=val_std, visible=True)
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Training Set Size",
            yaxis_title="Score",
            template='plotly_white',
            hovermode='closest'
        )
        
        return fig
    
    def create_feature_importance_plot(
        self,
        feature_importance: Dict,
        top_n: int = 10,
        title: str = "Feature Importance"
    ) -> go.Figure:
        """Create feature importance bar chart."""
        # Sort by importance
        sorted_features = sorted(
            feature_importance.items(),
            key=lambda x: abs(x[1]),
            reverse=True
        )[:top_n]
        
        features, importances = zip(*sorted_features)
        
        fig = go.Figure(data=[
            go.Bar(
                x=list(importances),
                y=list(features),
                orientation='h',
                marker=dict(color=list(importances), colorscale='Viridis')
            )
        ])
        
        fig.update_layout(
            title=title,
            xaxis_title="Importance",
            yaxis_title="Feature",
            template='plotly_white',
            height=max(400, top_n * 30)
        )
        
        return fig
    
    def generate_evaluation_report(
        self,
        model_name: str,
        task_type: str,
        metrics: Dict
    ) -> str:
        """Generate comprehensive evaluation report."""
        report = f"# Model Evaluation Report: {model_name}\n\n"
        report += f"## Task Type: {task_type.title()}\n\n"
        
        if task_type == 'regression':
            report += "## Regression Metrics\n\n"
            report += f"- **R² Score**: {metrics.get('r2', 0):.4f}\n"
            report += f"- **Adjusted R²**: {metrics.get('adjusted_r2', 0):.4f}\n"
            report += f"- **RMSE**: {metrics.get('rmse', 0):.4f}\n"
            report += f"- **MAE**: {metrics.get('mae', 0):.4f}\n"
            report += f"- **MAPE**: {metrics.get('mape', 0):.2f}%\n\n"
            
            if 'overfit_score' in metrics:
                overfit = metrics['overfit_score']
                if overfit > 0.1:
                    report += f"⚠️ **Warning**: Model may be overfitting (score: {overfit:.4f})\n\n"
        
        elif task_type == 'classification':
            report += "## Classification Metrics\n\n"
            report += f"- **Accuracy**: {metrics.get('accuracy', 0):.4f}\n"
            report += f"- **Precision**: {metrics.get('precision', 0):.4f}\n"
            report += f"- **Recall**: {metrics.get('recall', 0):.4f}\n"
            report += f"- **F1 Score**: {metrics.get('f1', 0):.4f}\n"
            
            if 'auc' in metrics:
                report += f"- **AUC-ROC**: {metrics['auc']:.4f}\n"
            
            report += "\n"
        
        return report
