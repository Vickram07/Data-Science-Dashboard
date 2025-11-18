"""Machine learning utilities."""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from typing import Tuple, Dict, List
import json


def prepare_ml_data(df: pd.DataFrame, target: str, features: List[str]) -> Tuple:
    """
    Prepare data for ML training with train/test split.

    Args:
        df: Input dataframe
        target: Target column name
        features: List of feature column names

    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    # Remove rows with missing values in target or features
    cols_to_check = [target] + features
    df_clean = df[cols_to_check].dropna()

    X = df_clean[features]
    y = df_clean[target]

    # Split 80/20
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    return X_train, X_test, y_train, y_test


def train_linear_regression(
    X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series
) -> Dict:
    """
    Train linear regression model with standard scaling.

    Args:
        X_train: Training features
        y_train: Training target
        X_test: Test features
        y_test: Test target

    Returns:
        dict: Model results including model, scaler, predictions, and metrics
    """
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train model
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    # Make predictions
    y_train_pred = model.predict(X_train_scaled)
    y_test_pred = model.predict(X_test_scaled)

    # Calculate metrics
    metrics = calculate_metrics(y_test, y_test_pred)
    metrics["train_r2"] = r2_score(y_train, y_train_pred)

    return {
        "model": model,
        "scaler": scaler,
        "y_test": y_test,
        "y_test_pred": y_test_pred,
        "metrics": metrics,
        "feature_names": list(X_train.columns),
    }


def calculate_metrics(y_true: pd.Series, y_pred: np.ndarray) -> Dict:
    """
    Calculate regression metrics.

    Args:
        y_true: True values
        y_pred: Predicted values

    Returns:
        dict: Dictionary with R², RMSE, and MAE
    """
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)

    return {"r2": float(r2), "rmse": float(rmse), "mae": float(mae)}


def get_feature_importance(model: LinearRegression, feature_names: List[str]) -> pd.DataFrame:
    """
    Extract feature coefficients from linear regression model.

    Args:
        model: Trained LinearRegression model
        feature_names: List of feature names

    Returns:
        pd.DataFrame: DataFrame with features and coefficients
    """
    importance_df = pd.DataFrame({"feature": feature_names, "coefficient": model.coef_})

    # Sort by absolute coefficient value
    importance_df["abs_coefficient"] = importance_df["coefficient"].abs()
    importance_df = importance_df.sort_values("abs_coefficient", ascending=False)
    importance_df = importance_df.drop("abs_coefficient", axis=1)
    importance_df = importance_df.reset_index(drop=True)

    return importance_df


def create_residual_plot(y_true: pd.Series, y_pred: np.ndarray) -> go.Figure:
    """
    Create residual plot for model diagnostics.

    Args:
        y_true: True values
        y_pred: Predicted values

    Returns:
        go.Figure: Plotly figure object
    """
    residuals = y_true - y_pred

    fig = go.Figure()

    # Scatter plot of residuals
    fig.add_trace(
        go.Scatter(
            x=y_pred,
            y=residuals,
            mode="markers",
            name="Residuals",
            marker=dict(color="blue", opacity=0.6),
        )
    )

    # Zero line
    fig.add_hline(y=0, line_dash="dash", line_color="red")

    fig.update_layout(
        title="Residual Plot",
        xaxis_title="Predicted Values",
        yaxis_title="Residuals",
        template="plotly_white",
        hovermode="closest",
    )

    return fig


def export_model_report(metrics: Dict, feature_importance: pd.DataFrame) -> str:
    """
    Generate model report as JSON string.

    Args:
        metrics: Dictionary of model metrics
        feature_importance: DataFrame with feature importance

    Returns:
        str: JSON string with model report
    """
    report = {
        "metrics": metrics,
        "feature_importance": feature_importance.to_dict(orient="records"),
    }

    return json.dumps(report, indent=2)
