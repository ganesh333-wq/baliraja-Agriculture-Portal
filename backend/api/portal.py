import pandas as pd
from pathlib import Path
from fastapi import APIRouter, Request, Form, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse

# Templates engine
from backend.templates import templates

# ML Singletons & fallbacks
from backend.ml.crop_inference import crop_recommender
from backend.ml.disease_inference import disease_classifier
from backend.ml.disease_fallback_db import disease_dic
from backend.ml.fertilizer_fallback_db import fertilizer_dic

router = APIRouter()

# Resolve absolute path to fertilizer csv
current_dir = Path(__file__).resolve().parent
FERTILIZER_CSV_PATH = current_dir.parent / "ml" / "fertilizer.csv"

@router.get("/")
def home(request: Request):
    return templates.TemplateResponse(request, "index.html", {"title": "Baliraja - Home"})

@router.get("/crop-recommend")
def crop_recommend(request: Request):
    return templates.TemplateResponse(request, "crop.html", {"title": "Baliraja - Crop Recommendation"})

@router.get("/fertilizer")
def fertilizer_recommendation(request: Request):
    return templates.TemplateResponse(request, "fertilizer.html", {"title": "Baliraja - Fertilizer Suggestion"})

@router.get("/disease-predict")
def disease_prediction_get(request: Request):
    return templates.TemplateResponse(request, "disease.html", {"title": "Baliraja - Disease Detection"})

@router.post("/crop-predict")
def crop_prediction(
    request: Request,
    nitrogen: int = Form(...),
    phosphorous: int = Form(...),
    pottasium: int = Form(...),
    ph: float = Form(...),
    temperature: float = Form(...),
    humidity: float = Form(...),
    rainfall: float = Form(...),
):
    try:
        final_prediction = crop_recommender.predict(
            nitrogen=nitrogen,
            phosphorous=phosphorous,
            pottasium=pottasium,
            ph=ph,
            temperature=temperature,
            humidity=humidity,
            rainfall=rainfall
        )
    except FileNotFoundError as fnf:
        raise HTTPException(status_code=503, detail=str(fnf))
    
    return templates.TemplateResponse(
        request,
        "crop-result.html",
        {
            "prediction": final_prediction,
            "title": "Baliraja - Crop Recommendation"
        }
    )

@router.post("/fertilizer-predict")
def fert_recommend(
    request: Request,
    cropname: str = Form(...),
    nitrogen: int = Form(...),
    phosphorous: int = Form(...),
    pottasium: int = Form(...),
):
    try:
        if not FERTILIZER_CSV_PATH.exists():
            raise FileNotFoundError(f"Fertilizer dataset not found at {FERTILIZER_CSV_PATH}")
            
        df = pd.read_csv(FERTILIZER_CSV_PATH)
        # Normalize crop name matching (case insensitive strip)
        crop_match = df[df['Crop'].str.lower() == cropname.strip().lower()]
        
        if crop_match.empty:
            raise HTTPException(status_code=404, detail=f"Crop '{cropname}' not found in configuration database.")
            
        nr = crop_match['N'].iloc[0]
        pr = crop_match['P'].iloc[0]
        kr = crop_match['K'].iloc[0]
    except Exception as e:
        if isinstance(e, HTTPException):
            raise e
        raise HTTPException(status_code=500, detail=f"Failed to read fertilizer configuration: {e}")

    n, p, k = nr - nitrogen, pr - phosphorous, kr - pottasium
    temp = {abs(n): "N", abs(p): "P", abs(k): "K"}
    max_value = temp[max(temp.keys())]

    if max_value == "N":
        key = 'NHigh' if n < 0 else "Nlow"
    elif max_value == "P":
        key = 'PHigh' if p < 0 else "Plow"
    else:
        key = 'KHigh' if k < 0 else "Klow"

    # Fetch advice from fallback database
    response = str(fertilizer_dic.get(key, "No advisory guidelines available for this nutrient state."))
    return templates.TemplateResponse(
        request,
        "fertilizer-result.html",
        {
            "recommendation": response,
            "title": "Baliraja - Fertilizer Suggestion"
        }
    )

@router.post("/disease-predict")
async def disease_prediction_post(request: Request, file: UploadFile = File(...)):
    img = await file.read()
    if not img:
        return templates.TemplateResponse(request, "disease.html", {"title": "Baliraja - Disease Detection"})
    
    try:
        prediction = disease_classifier.predict(img)
        response_text = str(disease_dic.get(prediction, f"Diagnostic details not found for classified disease: {prediction}"))
        return templates.TemplateResponse(
            request,
            "disease-result.html",
            {
                "prediction": response_text,
                "title": "Baliraja - Disease Detection"
            }
        )
    except FileNotFoundError as fnf:
        return HTMLResponse(content=f"Prediction failed: PyTorch model weights missing ({fnf})", status_code=503)
    except Exception as e:
        return HTMLResponse(content=f"Error during plant disease prediction: {str(e)}", status_code=500)
