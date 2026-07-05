import os
import pickle
import numpy as np
from pathlib import Path

class CropRecommender:
    _instance = None
    _model = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(CropRecommender, cls).__new__(cls, *args, **kwargs)
        return cls._instance

    def __init__(self):
        if self._model is None:
            self.load_model()

    def load_model(self):
        # Resolve path relative to this file
        current_dir = Path(__file__).resolve().parent
        model_path = current_dir / "RandomForest.pkl"
        
        if not model_path.exists():
            raise FileNotFoundError(f"Crop recommendation model not found at {model_path}")
            
        with open(model_path, "rb") as f:
            self._model = pickle.load(f)
        print("Crop recommendation model loaded successfully into registry singleton.")

    def predict(self, nitrogen: int, phosphorous: int, pottasium: int, temperature: float, humidity: float, ph: float, rainfall: float) -> str:
        if self._model is None:
            raise ValueError("Model is not loaded.")
        
        # Features: N, P, K, temperature, humidity, ph, rainfall
        data = np.array([[nitrogen, phosphorous, pottasium, temperature, humidity, ph, rainfall]])
        prediction = self._model.predict(data)[0]
        return str(prediction)

# Global singleton instance
crop_recommender = CropRecommender()
