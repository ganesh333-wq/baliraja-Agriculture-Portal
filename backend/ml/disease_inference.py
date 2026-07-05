import io
import torch
from PIL import Image
from torchvision import transforms
from pathlib import Path
from backend.ml.resnet9 import ResNet9

DISEASE_CLASSES = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
    'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_',
    'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Grape___Black_rot',
    'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy',
    'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy',
    'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight',
    'Potato___Late_blight', 'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy',
    'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 'Strawberry___healthy',
    'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 'Tomato___healthy'
]

class DiseaseClassifier:
    _instance = None
    _model = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(DiseaseClassifier, cls).__new__(cls, *args, **kwargs)
        return cls._instance

    def __init__(self):
        if self._model is None:
            self.load_model()

    def load_model(self):
        current_dir = Path(__file__).resolve().parent
        model_path = current_dir / "plant_disease_model.pth"
        
        if not model_path.exists():
            raise FileNotFoundError(f"Plant disease classification model not found at {model_path}")
        
        # ResNet9 model setup (3 input channels, number of target classes)
        self._model = ResNet9(3, len(DISEASE_CLASSES))
        try:
            self._model.load_state_dict(torch.load(
                model_path, map_location=torch.device('cpu'), weights_only=True
            ))
            self._model.eval()
            print("Plant disease classification model loaded successfully into registry singleton.")
        except Exception as e:
            print(f"Warning: Failed to load plant disease model from {model_path}: {e}")
            self._model = None

    def predict(self, img_bytes: bytes) -> str:
        if self._model is None:
            raise ValueError("Plant disease model is not loaded.")
        
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.ToTensor(),
        ])
        image = Image.open(io.BytesIO(img_bytes))
        img_t = transform(image)
        img_u = torch.unsqueeze(img_t, 0)
        
        with torch.no_grad():
            outputs = self._model(img_u)
            _, preds = torch.max(outputs, dim=1)
            
        return DISEASE_CLASSES[preds[0].item()]

# Global singleton instance
disease_classifier = DiseaseClassifier()
