"""ML Model Explainability using SHAP."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from typing import Dict, Optional, Any
import warnings

warnings.filterwarnings('ignore')

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


class ModelExplainer:
    """Explain model predictions using SHAP."""
    
    def __init__(self):
        self.explainer = None
        self.shap_values = None
    
    def create_explainer(self, model: Any, X: pd.DataFrame, model_type: str = 'auto'):
        """
        Create SHAP explainer for model.
        
        Args:
            model: Trained model
            X: Training data
            model_type: 'tree', 'linear', 'kernel', or 'auto'
        """
        if not SHAP_AVAILABLE:
            raise ImportError("SHAP not installed. Install with: pip install shap")
        
        if model_type == 'auto':
            # Auto-detect model type
            if hasattr(model, 'tree_'):
                model_type = 'tree'
            elif hasattr(model, 'coef_'):
                model_type = 'linear'
            else:
                model_type = 'kernel'
        
        if model_type == 'tree':
            self.explainer = shap.TreeExplainer(model)
        elif model_type == 'linear':
            self.explainer = shap.LinearExplainer(model, X)
        else:
            # Use KernelExplainer as fallback (slower)
            self.explainer = shap.KernelExplainer(model.predict, shap.sample(X, 100))
    
    def compute_shap_values(self, X: pd.DataFrame) -> np.ndarray:
        """
        Compute SHAP values.
        
        Args:
            X: Data to explain
            
        Returns:
            SHAP values array
        """
        if self.explainer is None:
            raise ValueError("Explainer not created. Call create_explainer first.")
        
        self.shap_values = self.explainer.shap_values(X)
        return self.shap_values
    
    def create_summary_plot(
        self,
        shap_values: np.ndarray,
        X: pd.DataFrame,
        title: str = "SHAP Summary Plot"
    ) -> go.Figure:
        """Create SHAP summary plot (beeswarm)."""
        # Get feature importance
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': mean_abs_shap
        }).sort_values('importance', ascending=True)
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            x=feature_importance['importance'],
            y=feature_importance['feature'],
            orientation='h',
            marker=dict(
                color=feature_importance['importance'],
                colorscale='Viridis'
            )
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Mean |SHAP Value|",
            yaxis_title="Feature",
            template='plotly_white',
            height=max(400, len(X.columns) * 25)
        )
        
        return fig
    
    def create_force_plot_data(
        self,
        shap_values: np.ndarray,
        X: pd.DataFrame,
        instance_idx: int = 0
    ) -> Dict:
        """
        Create data for force plot (waterfall chart).
        
        Args:
            shap_values: SHAP values
            X: Feature data
            instance_idx: Index of instance to explain
            
        Returns:
            Dictionary with plot data
        """
        instance_shap = shap_values[instance_idx]
        instance_features = X.iloc[instance_idx]
        
        # Sort by absolute SHAP value
        indices = np.argsort(np.abs(instance_shap))[::-1]
        
        return {
            'features': X.columns[indices].tolist(),
            'shap_values': instance_shap[indices].tolist(),
            'feature_values': instance_features.iloc[indices].tolist()
        }
    
    def create_waterfall_plot(
        self,
        shap_values: np.ndarray,
        X: pd.DataFrame,
        instance_idx: int = 0,
        max_features: int = 10,
        title: str = "SHAP Waterfall Plot"
    ) -> go.Figure:
        """Create waterfall plot for single prediction."""
        data = self.create_force_plot_data(shap_values, X, instance_idx)
        
        # Limit to top features
        features = data['features'][:max_features]
        values = data['shap_values'][:max_features]
        feature_vals = data['feature_values'][:max_features]
        
        # Create labels
        labels = [f"{f} = {v:.2f}" for f, v in zip(features, feature_vals)]
        
        fig = go.Figure()
        
        fig.add_trace(go.Waterfall(
            name="SHAP",
            orientation="h",
            y=labels,
            x=values,
            connector={"line": {"color": "rgb(63, 63, 63)"}},
            decreasing={"marker": {"color": "red"}},
            increasing={"marker": {"color": "green"}}
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title="SHAP Value",
            yaxis_title="Feature",
            template='plotly_white',
            height=max(400, len(features) * 40)
        )
        
        return fig
    
    def create_dependence_plot(
        self,
        shap_values: np.ndarray,
        X: pd.DataFrame,
        feature: str,
        title: Optional[str] = None
    ) -> go.Figure:
        """Create SHAP dependence plot for a feature."""
        if title is None:
            title = f"SHAP Dependence Plot: {feature}"
        
        feature_idx = X.columns.get_loc(feature)
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=X[feature],
            y=shap_values[:, feature_idx],
            mode='markers',
            marker=dict(
                color=shap_values[:, feature_idx],
                colorscale='RdBu',
                showscale=True,
                colorbar=dict(title="SHAP Value")
            )
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title=feature,
            yaxis_title=f"SHAP Value for {feature}",
            template='plotly_white'
        )
        
        return fig


def explain_prediction_simple(
    model: Any,
    X: pd.DataFrame,
    instance_idx: int = 0
) -> str:
    """
    Generate simple text explanation of prediction.
    
    Args:
        model: Trained model
        X: Feature data
        instance_idx: Index of instance to explain
        
    Returns:
        Text explanation
    """
    if not SHAP_AVAILABLE:
        return "SHAP not available. Install with: pip install shap"
    
    try:
        explainer = ModelExplainer()
        explainer.create_explainer(model, X.sample(min(100, len(X))))
        shap_values = explainer.compute_shap_values(X.iloc[[instance_idx]])
        
        data = explainer.create_force_plot_data(shap_values, X, 0)
        
        explanation = f"Prediction Explanation (Instance {instance_idx}):\n\n"
        explanation += "Top contributing features:\n"
        
        for i, (feat, val, shap_val) in enumerate(zip(
            data['features'][:5],
            data['feature_values'][:5],
            data['shap_values'][:5]
        ), 1):
            direction = "increases" if shap_val > 0 else "decreases"
            explanation += f"{i}. {feat} = {val:.2f} {direction} prediction by {abs(shap_val):.4f}\n"
        
        return explanation
    
    except Exception as e:
        return f"Could not generate explanation: {str(e)}"
