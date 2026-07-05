import os
from pathlib import Path
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

# Sub-routers
from backend.api.portal import router as portal_router
from backend.api.chat import router as chat_router
from backend.api.admin import router as admin_router
from backend.api.documents import router as documents_router

# Initialize FastAPI application
app = FastAPI(title="Baliraja Full-Stack Portal & RAG Backend (Refactored)")

# Ensure uploads directory exists
os.makedirs("uploads", exist_ok=True)

# Resolve path to static directory relative to this file
current_dir = Path(__file__).resolve().parent
static_dir = current_dir / "static"

# Mount static files
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# Include domain-specific routers
app.include_router(portal_router)
app.include_router(chat_router)
app.include_router(admin_router)
app.include_router(documents_router)

print("🚀 Baliraja FastAPI backend initialized with modular sub-routers.")
