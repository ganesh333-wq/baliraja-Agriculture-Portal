from fastapi import APIRouter, Request
from fastapi.responses import RedirectResponse

# Templates engine
from backend.templates import templates

# RAG & Vector store connections
from backend.rag.client import get_client, scroll

router = APIRouter()

@router.get("/admin")
def admin_root():
    return RedirectResponse(url="/admin/dashboard")

@router.get("/admin/dashboard")
def admin_dashboard(request: Request):
    chunks_count = 0
    docs_count = 0
    try:
        q_client = get_client()
        collection_info = q_client.get_collection("baliraja_kb")
        chunks_count = collection_info.points_count
    except Exception:
        pass
    
    try:
        results, _ = scroll(collection_name="baliraja_kb", limit=100, with_payload=True)
        docs = set()
        for r in results:
            doc_name = r.payload.get("document_name")
            if doc_name:
                docs.add(doc_name)
        docs_count = len(docs)
    except Exception:
        pass
    
    return templates.TemplateResponse(
        request,
        "admin/dashboard.html",
        {
            "active_page": "dashboard",
            "chunks_count": chunks_count,
            "docs_count": docs_count,
        }
    )

@router.get("/admin/logs")
def admin_logs_page(request: Request):
    document_list = []
    try:
        results, _ = scroll(collection_name="baliraja_kb", limit=1, with_payload=True)
        if results:
            document_list = ["active"]
    except Exception:
        pass
    
    return templates.TemplateResponse(
        request,
        "admin/logs.html",
        {
            "active_page": "logs",
            "document_list": document_list
        }
    )

@router.get("/admin/settings")
def admin_settings_page(request: Request):
    return templates.TemplateResponse(
        request,
        "admin/settings.html",
        {
            "active_page": "settings"
        }
    )
