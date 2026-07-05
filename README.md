# 🌾 Baliraja - Agriculture Portal 🌱

Baliraja is a smart, comprehensive agricultural portal built using a modern high-performance stack: **FastAPI (Python)** on the backend and a **React** application skeleton on the frontend. The platform integrates machine learning classifiers, deep learning computer vision, and a Retrieval-Augmented Generation (RAG) system to provide farmers, agronomists, and administrators with real-time decision-making support.

---

## 🔍 System Overview & Architecture

The application comprises three primary layers:
1. **Presentation Layer:** Serves responsive HTML/CSS/JS web templates (styled with Bootstrap) alongside a modular React client for upcoming dashboard screens.
2. **Application & Inference Layer (FastAPI):** Exposes endpoints for crop recommendation, fertilizer selection, plant disease classification, and conversational chat queries.
3. **Storage & Vector Layer:** Employs a local file-based database for tabular data, standard PyTorch/Pickle state serializations for model weights, and a Qdrant Vector database for semantic document snippet indexing.

### System Architecture
```mermaid
graph TD
    User([Farmer / Admin]) -->|Interacts with| UI[HTML/Bootstrap Templates & React Skeleton]
    UI -->|API Requests| FastAPI[FastAPI Backend Routes]
    
    subgraph FastAPI Backend
        FastAPI -->|Crop & Fertilizer Recommender| ML[ML Pipelines]
        FastAPI -->|Chatbot Endpoints| RAG[RAG Pipeline]
        FastAPI -->|Document Ingestion| Tasks[Tasks System]
    end

    subgraph Data & Models
        ML -->|Loads Model Weights| RF[Random Forest Classifier]
        ML -->|Loads Model Weights| RN9[ResNet9 PyTorch Model]
        ML -->|Reads Config Data| CSV[Nutrient & Fertilizer CSVs]
        
        Tasks -->|Parses PDF text| PDF[PyMuPDF Parser]
        Tasks -->|Generates Embeddings| Embed[Google AI Studio: gemini-embedding-001]
        Tasks -->|Indexes Chunks| Qdrant[(Qdrant Vector Database)]
        
        RAG -->|Queries Embeddings| Embed
        RAG -->|Semantic Search| Qdrant
        RAG -->|Generates Response| LLM[Groq: llama-3.3-70b-versatile]
    end
```

---

## 🔄 Workflow Operations

### 1. Offline Machine Learning Prediction Workflow
```mermaid
sequenceDiagram
    autonumber
    actor Farmer
    participant UI as Frontend Templates
    participant BE as FastAPI Backend
    participant ML as ML Engine (SciKit/PyTorch)
    
    Farmer->>UI: Input soil data (N,P,K,pH,temp,rain,humidity) / Upload crop leaf image
    UI->>BE: POST request to /crop-predict or /disease-predict
    BE->>ML: Pass features to CropRecommender or DiseaseClassifier
    Note over ML: Classifies inputs using loaded .pkl / .pth weights
    ML-->>BE: Returns class prediction (e.g., "rice" or "Apple___healthy")
    BE->>BE: Retrieve diagnostic advice from fallback dictionary mappings
    BE->>UI: Render response templates (crop-result.html / disease-result.html)
    UI-->>Farmer: Display recommended crop or disease remedies
```

### 2. Conversational RAG AI Chatbot Workflow
```mermaid
sequenceDiagram
    autonumber
    actor Farmer
    participant UI as Chat Widget UI
    participant BE as FastAPI Backend
    participant GEMINI as Google AI Studio API
    participant QD as Qdrant Vector DB
    participant GROQ as Groq Cloud API
    
    Farmer->>UI: Submit question ("How do I treat early blight in potato?")
    UI->>BE: POST to /api/chat
    BE->>GEMINI: Embed text query using gemini-embedding-001
    GEMINI-->>BE: Return query vector (768 dimensions)
    BE->>QD: Query collection "baliraja_kb" with query vector (limit=3)
    QD-->>BE: Return top-3 semantic text chunks & page numbers
    BE->>BE: Format prompt templates combining query & context
    BE->>GROQ: Send system prompt + user prompt to llama-3.3-70b-versatile
    GROQ-->>BE: Return natural language answers with source references
    BE-->>UI: Return JSON response containing answer & citations
    UI-->>Farmer: Render reply with clickable citation badges
```

### 3. Background Knowledge Base Ingestion Workflow
```mermaid
sequenceDiagram
    autonumber
    actor Admin
    participant UI as Admin Dashboard
    participant BE as FastAPI Backend
    participant Tasks as Background Tasks
    participant GEMINI as Google AI Studio API
    participant QD as Qdrant Vector DB
    
    Admin->>UI: Upload agricultural policy/guidebook (PDF)
    UI->>BE: POST to /api/v1/admin/documents/upload
    BE->>Tasks: Spawn process_pdf_background task
    BE-->>UI: Return 200 OK (Upload Success / indexing started)
    Note over Tasks, QD: Executed asynchronously in background
    Tasks->>Tasks: Load PDF & parse pages using PyMuPDF
    loop For each page chunk
        Tasks->>GEMINI: Call gemini-embedding-001
        GEMINI-->>Tasks: Return chunk vector embedding
        Tasks->>Tasks: Create Qdrant index point structure
    end
    Tasks->>QD: Upsert batch points to "baliraja_kb" collection
```

### Detailed User Workflow Diagram
Here is a high-resolution detailed user workflow diagram outlining client interactions, backend execution routes, and external data storage/API pipelines:

<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 600" width="100%" height="auto" style="border-radius: 12px; background: #0f172a; border: 1px solid #334155; font-family: system-ui, -apple-system, sans-serif; box-shadow: 0 10px 15px -3px rgba(0,0,0,0.5);">
  <!-- Definitions for gradients and shadows -->
  <defs>
    <filter id="card-shadow" x="-5%" y="-5%" width="110%" height="110%">
      <feDropShadow dx="0" dy="4" stdDeviation="6" flood-color="#000000" flood-opacity="0.5"/>
    </filter>
    
    <!-- Gradients -->
    <linearGradient id="gradient-green" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#047857"/>
      <stop offset="100%" stop-color="#10b981"/>
    </linearGradient>
    <linearGradient id="gradient-amber" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#b45309"/>
      <stop offset="100%" stop-color="#f59e0b"/>
    </linearGradient>
    <linearGradient id="gradient-purple" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#6d28d9"/>
      <stop offset="100%" stop-color="#8b5cf6"/>
    </linearGradient>
    <linearGradient id="gradient-gray" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#1e293b"/>
      <stop offset="100%" stop-color="#334155"/>
    </linearGradient>

    <!-- Markers for arrows -->
    <marker id="arrow-green" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#10b981"/>
    </marker>
    <marker id="arrow-amber" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#f59e0b"/>
    </marker>
    <marker id="arrow-purple" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#8b5cf6"/>
    </marker>
  </defs>

  <!-- Title -->
  <text x="500" y="40" text-anchor="middle" font-size="22" font-weight="bold" fill="#f8fafc" letter-spacing="1">BALIRAJA USER WORKFLOW PATHS</text>
  <text x="500" y="60" text-anchor="middle" font-size="13" fill="#94a3b8">Interactive pipeline routing from client interfaces to backend inference systems and services</text>

  <!-- COLUMN HEADERS -->
  <text x="170" y="95" text-anchor="middle" font-size="14" font-weight="bold" fill="#38bdf8">I. CLIENT FRONTEND UI</text>
  <text x="500" y="95" text-anchor="middle" font-size="14" font-weight="bold" fill="#38bdf8">II. FASTAPI BACKEND CONTROLLER</text>
  <text x="830" y="95" text-anchor="middle" font-size="14" font-weight="bold" fill="#38bdf8">III. MODEL REGISTRY & DATA LAYER</text>

  <!-- COLUMN 1: CLIENT FRONTEND -->
  <!-- Card 1: Soil Parameters Form -->
  <rect x="50" y="115" width="240" height="110" rx="10" fill="url(#gradient-gray)" stroke="#10b981" stroke-width="1.5" filter="url(#card-shadow)"/>
  <rect x="50" y="115" width="8" height="110" rx="1" fill="#10b981" />
  <text x="70" y="145" font-size="15" font-weight="bold" fill="#f8fafc">Soil Parameters Form</text>
  <text x="70" y="170" font-size="12" fill="#94a3b8">Fields: N, P, K, pH, Temperature,</text>
  <text x="70" y="188" font-size="12" fill="#94a3b8">Humidity, Rainfall, State & City</text>
  <rect x="70" y="200" width="85" height="16" rx="3" fill="#10b981" fill-opacity="0.2"/>
  <text x="75" y="212" font-size="10" font-weight="bold" fill="#10b981">ML CLASSIFIER</text>

  <!-- Card 2: Image Uploader -->
  <rect x="50" y="255" width="240" height="110" rx="10" fill="url(#gradient-gray)" stroke="#f59e0b" stroke-width="1.5" filter="url(#card-shadow)"/>
  <rect x="50" y="255" width="8" height="110" rx="1" fill="#f59e0b" />
  <text x="70" y="285" font-size="15" font-weight="bold" fill="#f8fafc">Leaf Image Diagnostics</text>
  <text x="70" y="310" font-size="12" fill="#94a3b8">Input: Upload plant disease image</text>
  <text x="70" y="328" font-size="12" fill="#94a3b8">Outputs: Disease labels & remedies</text>
  <rect x="70" y="340" width="85" height="16" rx="3" fill="#f59e0b" fill-opacity="0.2"/>
  <text x="75" y="352" font-size="10" font-weight="bold" fill="#f59e0b">DEEP LEARNING</text>

  <!-- Card 3: Chat Interface -->
  <rect x="50" y="395" width="240" height="120" rx="10" fill="url(#gradient-gray)" stroke="#8b5cf6" stroke-width="1.5" filter="url(#card-shadow)"/>
  <rect x="50" y="395" width="8" height="120" rx="1" fill="#8b5cf6" />
  <text x="70" y="425" font-size="15" font-weight="bold" fill="#f8fafc">RAG Chat Assistant</text>
  <text x="70" y="450" font-size="12" fill="#94a3b8">Input: Natural query text</text>
  <text x="70" y="468" font-size="12" fill="#94a3b8">Outputs: Natural replies with page</text>
  <text x="70" y="486" font-size="12" fill="#94a3b8">source citations</text>
  <rect x="70" y="495" width="75" height="16" rx="3" fill="#8b5cf6" fill-opacity="0.2"/>
  <text x="75" y="507" font-size="10" font-weight="bold" fill="#8b5cf6">RAG COGNITION</text>

  <!-- COLUMN 2: FASTAPI BACKEND CORE -->
  <!-- Card 1: Random Forest Pipeline -->
  <rect x="380" y="115" width="240" height="110" rx="10" fill="url(#gradient-gray)" stroke="#334155" stroke-width="1.5" filter="url(#card-shadow)"/>
  <text x="400" y="145" font-size="15" font-weight="bold" fill="#f8fafc">Crop & Fert Pipeline</text>
  <text x="400" y="170" font-size="12" fill="#94a3b8">Engine: RandomForest.pkl</text>
  <text x="400" y="188" font-size="12" fill="#94a3b8">Resolves: Ideal crop & fertilizer</text>
  <text x="400" y="206" font-size="12" fill="#94a3b8">NPK deficiency recommendations</text>

  <!-- Card 2: ResNet9 vision Pipeline -->
  <rect x="380" y="255" width="240" height="110" rx="10" fill="url(#gradient-gray)" stroke="#334155" stroke-width="1.5" filter="url(#card-shadow)"/>
  <text x="400" y="285" font-size="15" font-weight="bold" fill="#f8fafc">ResNet9 CNN Classifier</text>
  <text x="400" y="310" font-size="12" fill="#94a3b8">Engine: plant_disease_model.pth</text>
  <text x="400" y="328" font-size="12" fill="#94a3b8">Resolves: 38 distinct crop-disease</text>
  <text x="400" y="346" font-size="12" fill="#94a3b8">target classification labels</text>

  <!-- Card 3: RAG Coordinator -->
  <rect x="380" y="395" width="240" height="120" rx="10" fill="url(#gradient-gray)" stroke="#334155" stroke-width="1.5" filter="url(#card-shadow)"/>
  <text x="400" y="425" font-size="15" font-weight="bold" fill="#f8fafc">RAG Query Orchestrator</text>
  <text x="400" y="450" font-size="12" fill="#94a3b8">1. Embeds query via Google API</text>
  <text x="400" y="468" font-size="12" fill="#94a3b8">2. Vector Search (Qdrant)</text>
  <text x="400" y="486" font-size="12" fill="#94a3b8">3. Context Generator & LLM call</text>

  <!-- COLUMN 3: REGISTRIES & APIS -->
  <!-- Card 1: Local Datasets -->
  <rect x="710" y="115" width="240" height="110" rx="10" fill="url(#gradient-gray)" stroke="#334155" stroke-width="1.5" filter="url(#card-shadow)"/>
  <text x="730" y="145" font-size="15" font-weight="bold" fill="#f8fafc">Nutrient Datasets</text>
  <text x="730" y="170" font-size="12" fill="#94a3b8">Resource: fertilizer.csv</text>
  <text x="730" y="188" font-size="12" fill="#94a3b8">Resource: disease_fallback_db.py</text>
  <text x="730" y="206" font-size="12" fill="#94a3b8">Resource: crop_recommendation.csv</text>

  <!-- Card 2: Qdrant Vector Store -->
  <rect x="710" y="255" width="240" height="110" rx="10" fill="url(#gradient-gray)" stroke="#334155" stroke-width="1.5" filter="url(#card-shadow)"/>
  <text x="730" y="285" font-size="15" font-weight="bold" fill="#f8fafc">Qdrant Vector Database</text>
  <text x="730" y="310" font-size="12" fill="#94a3b8">Collection: baliraja_kb</text>
  <text x="730" y="328" font-size="12" fill="#94a3b8">Dimensions: 768-D (Cosine distance)</text>
  <text x="730" y="346" font-size="12" fill="#94a3b8">Indexed chunks: Local advisory files</text>

  <!-- Card 3: Cloud APIs -->
  <rect x="710" y="395" width="240" height="120" rx="10" fill="url(#gradient-gray)" stroke="#334155" stroke-width="1.5" filter="url(#card-shadow)"/>
  <text x="730" y="425" font-size="15" font-weight="bold" fill="#f8fafc">External LLM & API Cloud</text>
  <text x="730" y="450" font-size="12" fill="#94a3b8">Provider: Google AI Studio</text>
  <text x="730" y="468" font-size="12" fill="#94a3b8">  - gemini-embedding-001</text>
  <text x="730" y="486" font-size="12" fill="#94a3b8">Provider: Groq Cloud LLM</text>
  <text x="730" y="504" font-size="12" fill="#94a3b8">  - llama-3.3-70b-versatile</text>

  <!-- CONNECTION PATHS (ARROWS) -->
  <!-- Soil Form -> ML Pipeline -->
  <path d="M 290 170 Q 335 170 335 170 T 380 170" fill="none" stroke="#10b981" stroke-width="2" marker-end="url(#arrow-green)"/>
  <!-- ML Pipeline -> Local Datasets -->
  <path d="M 620 170 Q 665 170 665 170 T 710 170" fill="none" stroke="#10b981" stroke-width="2" marker-end="url(#arrow-green)"/>

  <!-- Leaf Diagnostics -> ResNet9 CNN -->
  <path d="M 290 310 Q 335 310 335 310 T 380 310" fill="none" stroke="#f59e0b" stroke-width="2" marker-end="url(#arrow-amber)"/>

  <!-- Chat Assistant -> RAG Orchestrator -->
  <path d="M 290 455 Q 335 455 335 455 T 380 455" fill="none" stroke="#8b5cf6" stroke-width="2" marker-end="url(#arrow-purple)"/>
  
  <!-- RAG Orchestrator -> Qdrant search & response -->
  <path d="M 620 425 Q 665 425 665 310 T 710 310" fill="none" stroke="#8b5cf6" stroke-width="2" marker-end="url(#arrow-purple)"/>
  <!-- RAG Orchestrator -> Cloud APIs -->
  <path d="M 620 480 Q 665 480 665 455 T 710 455" fill="none" stroke="#8b5cf6" stroke-width="2" marker-end="url(#arrow-purple)"/>
</svg>

***

## 📁 Project Structure

Following refactoring to improve modularity and reduce folder nesting, the project structure is layed out as follows:

```
baliraja-Agriculture-Portal/
├── backend/                   # FastAPI Backend Application
│   ├── api/                   # Routing controllers & payload contracts
│   │   ├── admin.py           # Admin panel route handlers
│   │   ├── chat.py            # AI Chatbot endpoint
│   │   ├── documents.py       # PDF document uploading controllers
│   │   ├── portal.py          # Legacy user forms and views
│   │   └── schemas.py         # Consolidated Pydantic models & request schemas
│   ├── ml/                    # Machine Learning Inference System
│   │   ├── RandomForest.pkl   # Serialized Random Forest model for crop prediction
│   │   ├── crop_inference.py  # Crop recommendation model singleton
│   │   ├── crop_recommendation.csv
│   │   ├── crop_training.py   # Training script for RandomForest model
│   │   ├── disease_fallback_db.py # Local disease descriptions & remedies
│   │   ├── disease_inference.py # PyTorch Disease classification singleton
│   │   ├── fertilizer.csv     # Target crop N,P,K requirements database
│   │   ├── fertilizer_fallback_db.py # Nutrient deficiency recommendations
│   │   ├── plant_disease_model.pth # ResNet9 PyTorch weights for vision model
│   │   └── resnet9.py         # PyTorch ResNet9 CNN architecture definition
│   ├── rag/                   # Retrieval-Augmented Generation Engine
│   │   ├── client.py          # Qdrant client connection & search operations
│   │   ├── llm_provider.py    # Google Embeddings & Groq completions adapter
│   │   └── parser.py          # PDF document text extraction & chunking utils
│   ├── static/                # Static assets (CSS, images, icons, script helpers)
│   ├── templates/             # Jinja2 HTML layouts, forms, and result pages
│   ├── config.py              # Environment configuration & variables loader
│   ├── main.py                # Backend entry point, mounts routes & static directory
│   ├── tasks.py               # Background ingestion and vector indexing tasks
│   └── templates.py           # Jinja2 template initialization & url_for overrides
├── frontend/                  # React Single-Page Application
│   ├── src/
│   │   └── app/               # React entry components, styling and main shell
│   ├── package.json           # Node packages configuration
│   └── vite.config.ts         # Vite bundler, proxy configuration to backend
├── requirements.txt           # Python packages and modules specifications
└── .env                       # Local secrets, database credentials & API keys (ignored)
```

---

## 🔌 API Endpoints Specifications

### Crop Recommendation
* **Route:** `POST /crop-predict`
* **Content-Type:** `application/x-www-form-urlencoded`
* **Parameters:**
  * `nitrogen` (int): Soil Nitrogen content (ppm).
  * `phosphorous` (int): Soil Phosphorous content (ppm).
  * `pottasium` (int): Soil Potassium content (ppm).
  * `ph` (float): Soil pH level.
  * `temperature` (float): Soil/Ambient temperature (°C).
  * `humidity` (float): Relative humidity (%).
  * `rainfall` (float): Average rainfall (mm).
* **Response:** HTML template containing recommended crop name.

### Fertilizer Recommendation
* **Route:** `POST /fertilizer-predict`
* **Content-Type:** `application/x-www-form-urlencoded`
* **Parameters:**
  * `cropname` (str): Target crop name (e.g. "rice", "cotton").
  * `nitrogen` (int): Current soil Nitrogen level.
  * `phosphorous` (int): Current soil Phosphorous level.
  * `pottasium` (int): Current soil Potassium level.
* **Response:** HTML template containing nutrient deficiency analysis and recommendations.

### Crop Disease Detection
* **Route:** `POST /disease-predict`
* **Content-Type:** `multipart/form-data`
* **Files:**
  * `file` (bytes): Crop leaf image.
* **Response:** HTML template indicating class prediction (e.g. `Potato___Late_blight`) along with treatment instructions.

### AI Chatbot Assistant
* **Route:** `POST /api/chat`
* **Content-Type:** `application/json`
* **Request Body:**
  ```json
  {
    "message": "Farmer's query text string"
  }
  ```
* **Response:**
  ```json
  {
    "response": "AI generated answer string citing relevant documents",
    "citations": [
      {
        "document": "advisory_guide.pdf",
        "page": 4
      }
    ]
  }
  ```

### Document Upload (Admin)
* **Route:** `POST /api/v1/admin/documents/upload`
* **Content-Type:** `multipart/form-data`
* **Files:**
  * `file` (bytes): PDF document to process and index.
* **Response:**
  ```json
  {
    "message": "Successfully uploaded 'filename.pdf'. Ingestion started in the background."
  }
  ```

---

## 🛠️ Installation & Configuration

### Prerequisites
- Python 3.10+
- Node.js (for React frontend)
- A running Qdrant instance (optional, defaults to local memory if unconfigured)

### Installation Steps

1. **Clone the Repository**
   ```bash
   git clone https://github.com/ganesh333-wq/baliraja-Agriculture-Portal.git
   cd baliraja-Agriculture-Portal
   ```

2. **Setup Virtual Environment and Dependencies**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Configure Environment variables**
   Create a `.env` file in the project root:
   ```env
   GOOGLE_AI_STUDIO_API_KEY=AIzaSyD...your_key
   GROQ_API_KEY=gsk_yH...your_key
   QDRANT_URL=http://localhost:6333
   ```

4. **Prepare Frontend Packages**
   ```bash
   cd frontend
   npm install
   cd ..
   ```

---

## 🚀 Execution & Verification

### Running the Backend
From the project root:
```bash
source venv/bin/activate
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```
This launches the FastAPI application at [http://127.0.0.1:8000](http://127.0.0.1:8000). The interactive swagger API documentation is accessible at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

### Running the Frontend
From the `frontend` folder:
```bash
npm run dev
```
This runs the React dev server at [http://localhost:3000](http://localhost:3000), routing `/api` requests to the local backend.

### Pipeline Test Script
A pipeline validator script is available inside the environment to check endpoints end-to-end. Activate your virtual environment and execute:
```bash
python -m backend.main
# Run this in a separate shell window to execute tests:
python -m unittest tests/test_pipelines.py
```
*(If you are running the test helper script directly, run `python -m backend.main` and execute the API calls against it.)*
