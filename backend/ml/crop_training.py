import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle
import os

# Resolve path relative to this file
from pathlib import Path
current_dir = Path(__file__).resolve().parent

# Load dataset
dataset_path = current_dir / "crop_recommendation.csv"
data = pd.read_csv(dataset_path)

# Features and label
X = data[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
y = data['label']

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X, y)

# Save model to ml/
model_save_path = current_dir / "RandomForest.pkl"
with open(model_save_path, 'wb') as f:
    pickle.dump(model, f)

print(f"✅ Model trained and saved to {model_save_path}")


