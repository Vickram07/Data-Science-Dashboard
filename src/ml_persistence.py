"""ML Model Persistence - Save and load trained models."""

import pickle
import joblib
import json
import os
from datetime import datetime
from typing import Dict, Optional, Any
import pandas as pd

from src.ml_metadata import ModelMetadata, create_model_card


class ModelPersistence:
    """Save and load trained models with metadata."""
    
    def __init__(self, models_dir: str = "saved_models"):
        """
        Initialize model persistence.
        
        Args:
            models_dir: Directory to save models
        """
        self.models_dir = models_dir
        os.makedirs(models_dir, exist_ok=True)
    
    def save_model(
        self,
        model: Any,
        metadata: ModelMetadata,
        scaler: Optional[Any] = None,
        format: str = 'joblib'
    ) -> str:
        """
        Save model with metadata.
        
        Args:
            model: Trained model
            metadata: Model metadata
            scaler: Optional scaler
            format: 'joblib' or 'pickle'
            
        Returns:
            Path to saved model
        """
        # Create model directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = f"{metadata.model_key}_{timestamp}"
        model_path = os.path.join(self.models_dir, model_name)
        os.makedirs(model_path, exist_ok=True)
        
        # Save model
        if format == 'joblib':
            model_file = os.path.join(model_path, 'model.joblib')
            joblib.dump(model, model_file)
        else:
            model_file = os.path.join(model_path, 'model.pkl')
            with open(model_file, 'wb') as f:
                pickle.dump(model, f)
        
        # Save scaler if provided
        if scaler is not None:
            scaler_file = os.path.join(model_path, 'scaler.joblib')
            joblib.dump(scaler, scaler_file)
        
        # Save metadata
        metadata_file = os.path.join(model_path, 'metadata.json')
        with open(metadata_file, 'w') as f:
            f.write(metadata.to_json())
        
        # Create model card
        card = create_model_card(metadata)
        card_file = os.path.join(model_path, 'MODEL_CARD.md')
        with open(card_file, 'w') as f:
            f.write(card)
        
        return model_path
    
    def load_model(
        self,
        model_path: str,
        load_scaler: bool = True
    ) -> Dict:
        """
        Load model with metadata.
        
        Args:
            model_path: Path to model directory
            load_scaler: Whether to load scaler
            
        Returns:
            Dictionary with model, metadata, and scaler
        """
        result = {}
        
        # Load model
        joblib_file = os.path.join(model_path, 'model.joblib')
        pickle_file = os.path.join(model_path, 'model.pkl')
        
        if os.path.exists(joblib_file):
            result['model'] = joblib.load(joblib_file)
        elif os.path.exists(pickle_file):
            with open(pickle_file, 'rb') as f:
                result['model'] = pickle.load(f)
        else:
            raise FileNotFoundError("Model file not found")
        
        # Load scaler
        if load_scaler:
            scaler_file = os.path.join(model_path, 'scaler.joblib')
            if os.path.exists(scaler_file):
                result['scaler'] = joblib.load(scaler_file)
        
        # Load metadata
        metadata_file = os.path.join(model_path, 'metadata.json')
        if os.path.exists(metadata_file):
            with open(metadata_file, 'r') as f:
                result['metadata'] = ModelMetadata.from_json(f.read())
        
        return result
    
    def list_saved_models(self) -> pd.DataFrame:
        """
        List all saved models.
        
        Returns:
            DataFrame with model information
        """
        models = []
        
        for model_dir in os.listdir(self.models_dir):
            model_path = os.path.join(self.models_dir, model_dir)
            
            if not os.path.isdir(model_path):
                continue
            
            metadata_file = os.path.join(model_path, 'metadata.json')
            if os.path.exists(metadata_file):
                with open(metadata_file, 'r') as f:
                    metadata = ModelMetadata.from_json(f.read())
                
                models.append({
                    'Path': model_dir,
                    'Model': metadata.model_name,
                    'Task': metadata.task_type,
                    'Created': metadata.created_at,
                    'Training Time': metadata.training_time,
                    'Samples': metadata.n_samples_train
                })
        
        return pd.DataFrame(models)
    
    def delete_model(self, model_path: str) -> bool:
        """
        Delete a saved model.
        
        Args:
            model_path: Path to model directory
            
        Returns:
            True if successful
        """
        import shutil
        
        full_path = os.path.join(self.models_dir, model_path) if not os.path.isabs(model_path) else model_path
        
        if os.path.exists(full_path):
            shutil.rmtree(full_path)
            return True
        
        return False
    
    def export_model_as_python(
        self,
        model_path: str,
        output_file: str
    ) -> str:
        """
        Export model as standalone Python script.
        
        Args:
            model_path: Path to model directory
            output_file: Output Python file path
            
        Returns:
            Path to generated script
        """
        # Load model and metadata
        loaded = self.load_model(model_path)
        model = loaded['model']
        metadata = loaded.get('metadata')
        
        # Generate Python script
        script = f'''"""
Standalone prediction script for {metadata.model_name if metadata else 'Model'}
Generated on {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
"""

import numpy as np
import pandas as pd
import joblib

# Load model
model = joblib.load('{os.path.join(model_path, "model.joblib")}')

# Load scaler if exists
try:
    scaler = joblib.load('{os.path.join(model_path, "scaler.joblib")}')
    has_scaler = True
except:
    has_scaler = False

def predict(X):
    """
    Make predictions.
    
    Args:
        X: Input features (numpy array or pandas DataFrame)
        
    Returns:
        Predictions
    """
    if has_scaler:
        X_scaled = scaler.transform(X)
        return model.predict(X_scaled)
    else:
        return model.predict(X)

if __name__ == "__main__":
    # Example usage
    print("Model loaded successfully!")
    print("Use predict(X) to make predictions")
'''
        
        with open(output_file, 'w') as f:
            f.write(script)
        
        return output_file
    
    def export_model_as_api(
        self,
        model_path: str,
        output_file: str,
        framework: str = 'flask'
    ) -> str:
        """
        Export model as REST API code.
        
        Args:
            model_path: Path to model directory
            output_file: Output Python file path
            framework: 'flask' or 'fastapi'
            
        Returns:
            Path to generated API script
        """
        # Load metadata
        loaded = self.load_model(model_path)
        metadata = loaded.get('metadata')
        
        if framework == 'flask':
            script = f'''"""
Flask API for {metadata.model_name if metadata else 'Model'}
Generated on {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
"""

from flask import Flask, request, jsonify
import numpy as np
import pandas as pd
import joblib
import os

app = Flask(__name__)

# Load model
MODEL_PATH = '{model_path}'
model = joblib.load(os.path.join(MODEL_PATH, 'model.joblib'))

try:
    scaler = joblib.load(os.path.join(MODEL_PATH, 'scaler.joblib'))
    has_scaler = True
except:
    has_scaler = False

@app.route('/predict', methods=['POST'])
def predict():
    """Make predictions."""
    try:
        data = request.get_json()
        X = pd.DataFrame(data['features'])
        
        if has_scaler:
            X_scaled = scaler.transform(X)
            predictions = model.predict(X_scaled)
        else:
            predictions = model.predict(X)
        
        return jsonify({{
            'predictions': predictions.tolist(),
            'success': True
        }})
    
    except Exception as e:
        return jsonify({{
            'error': str(e),
            'success': False
        }}), 400

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({{'status': 'healthy'}})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
'''
        else:  # fastapi
            script = f'''"""
FastAPI for {metadata.model_name if metadata else 'Model'}
Generated on {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import pandas as pd
import joblib
import os
from typing import List

app = FastAPI()

# Load model
MODEL_PATH = '{model_path}'
model = joblib.load(os.path.join(MODEL_PATH, 'model.joblib'))

try:
    scaler = joblib.load(os.path.join(MODEL_PATH, 'scaler.joblib'))
    has_scaler = True
except:
    has_scaler = False

class PredictionRequest(BaseModel):
    features: List[List[float]]

class PredictionResponse(BaseModel):
    predictions: List[float]
    success: bool

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """Make predictions."""
    try:
        X = pd.DataFrame(request.features)
        
        if has_scaler:
            X_scaled = scaler.transform(X)
            predictions = model.predict(X_scaled)
        else:
            predictions = model.predict(X)
        
        return PredictionResponse(
            predictions=predictions.tolist(),
            success=True
        )
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/health")
async def health():
    """Health check endpoint."""
    return {{"status": "healthy"}}
'''
        
        with open(output_file, 'w') as f:
            f.write(script)
        
        return output_file
