import os
from fastapi import APIRouter, Request, File, UploadFile, BackgroundTasks
from fastapi.responses import JSONResponse

# Templates engine
from backend.templates import templates

# RAG & Vector Store client
from backend.rag.client import scroll
from backend.tasks import process_pdf_background

router = APIRouter()

# Ensure local uploads directory exists
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@router.get("/admin/upload")
def admin_upload_page(request: Request):
    return templates.TemplateResponse(
        request,
        "admin/upload.html",
        {
            "active_page": "upload",
            "title": "Admin - Upload Documents"
        }
    )

@router.get("/admin/documents")
def admin_documents_page(request: Request):
    document_list = []
    try:
        results, _ = scroll(collection_name="baliraja_kb", limit=100, with_payload=True)
        docs = set()
        for r in results:
            doc_name = r.payload.get("document_name")
            if doc_name:
                docs.add(doc_name)
        document_list = sorted(list(docs))
    except Exception:
        pass
    
    return templates.TemplateResponse(
        request,
        "admin/documents.html",
        {
            "active_page": "documents",
            "document_list": document_list,
        }
    )

@router.post("/api/v1/admin/documents/upload")
async def admin_upload_api(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        return JSONResponse(content={"error": "Only PDF files are supported for MVP ingestion."}, status_code=400)
    
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    try:
        # Save file to uploads folder
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        # Parse and embed in background task
        background_tasks.add_task(process_pdf_background, file_path, file.filename)
        return JSONResponse(content={"message": f"Successfully uploaded '{file.filename}'. Ingestion started in the background."})
    except Exception as e:
        return JSONResponse(content={"error": f"Failed to save and ingest file: {str(e)}"}, status_code=500)
