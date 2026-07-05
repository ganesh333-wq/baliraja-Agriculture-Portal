import os
from pathlib import Path
from fastapi.templating import Jinja2Templates

# Resolve absolute path to backend/templates
current_dir = Path(__file__).resolve().parent
templates_dir = current_dir / "templates"

templates = Jinja2Templates(directory=str(templates_dir))

# Custom url_for to match legacy Flask-like routing names used in templates
def url_for(name: str, **path_params):
    if name == 'static':
        filename = path_params.get('filename')
        return f"/static/{filename}"
    
    route_map = {
        'home': '/',
        'crop_recommend': '/crop-recommend',
        'crop_prediction': '/crop-predict',
        'fertilizer_recommendation': '/fertilizer',
        'fert_recommend': '/fertilizer-predict',
        'disease_prediction': '/disease-predict',
        'admin_upload': '/admin/upload'
    }
    return route_map.get(name, "/")

templates.env.globals['url_for'] = url_for
