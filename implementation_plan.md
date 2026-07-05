# 🌾 Baliraja Agriculture Portal – Enterprise RAG Architecture Design Document

> **Version**: 1.0  
> **Date**: July 5, 2026  
> **Project**: Baliraja Agriculture Portal  
> **Author**: AI Architecture Team  
> **Revision**: 1.1 – Updated to API-based model stack (Google AI Studio + Voyage AI + Groq)  

---

# TABLE OF CONTENTS

1. [Part 1 – Project Analysis](#part-1--project-analysis)
2. [Part 2 – Agriculture RAG Use Cases](#part-2--agriculture-rag-use-cases)
3. [Part 3 – Knowledge Base Management](#part-3--knowledge-base-management)
4. [Part 4 – Admin Panel Architecture](#part-4--admin-panel-architecture)
5. [Part 5 – Document Processing Pipeline](#part-5--document-processing-pipeline)
6. [Part 6 – Chunking Strategy](#part-6--chunking-strategy)
7. [Part 7 – Embedding Models (Free API)](#part-7--embedding-models-free-api)
8. [Part 8 – Vector Database](#part-8--vector-database)
9. [Part 9 – Retrieval Pipeline](#part-9--retrieval-pipeline)
10. [Part 10 – Reranking](#part-10--reranking)
11. [Part 11 – LLM (Free API)](#part-11--llm-free-api)
12. [Part 12 – Advanced Features](#part-12--advanced-features)
13. [Part 13 – Complete System Architecture](#part-13--complete-system-architecture)
14. [Part 14 – Technology Stack](#part-14--technology-stack)
15. [Part 15 – Implementation Roadmap](#part-15--implementation-roadmap)
16. [Part 16 – Deliverables](#part-16--deliverables)

---

# PART 1 – PROJECT ANALYSIS

## 1.1 Overall Project Architecture

The **Baliraja Agriculture Portal** is a monolithic Python Flask web application providing three core agricultural advisory services. Based on the codebase analysis:

```mermaid
graph TB
    subgraph "Frontend - Jinja2 Templates"
        A[index.html - Home] --> B[crop.html - Crop Form]
        A --> C[fertilizer.html - Fertilizer Form]
        A --> D[disease.html - Disease Upload]
        B --> E[crop-result.html]
        C --> F[fertilizer-result.html]
        D --> G[disease-result.html]
    end
    
    subgraph "Backend - Flask"
        H["app.py (7KB, 185 lines)"]
        I[config.py - API Key]
    end
    
    subgraph "ML Models"
        J["ResNet9 - Disease Detection (26MB .pth)"]
        K["RandomForest - Crop Recommendation (3.7MB .pkl)"]
    end
    
    subgraph "Knowledge Dictionaries"
        L["disease.py (34KB) - 38 disease entries"]
        M["fertilizer.py (7KB) - 6 nutrient entries"]
    end
    
    subgraph "Data"
        N["crop_recommendation.csv (148KB)"]
        O["fertilizer.csv (620B)"]
    end
    
    H --> J
    H --> K
    H --> L
    H --> M
    K --> N
    H --> O
```

### Key Architecture Facts (from code analysis)

| Component | Details |
|-----------|---------|
| **Framework** | Flask 2.3.2 |
| **Language** | Python (Runtime.txt present) |
| **Frontend** | Jinja2 templates + Bootstrap 4.3.1 + Font Awesome + jQuery |
| **ML Framework** | PyTorch (ResNet9 for disease detection), scikit-learn (RandomForest for crop recommendation) |
| **Deployment** | Gunicorn (`Procfile`: `web: gunicorn app:app --log-level debug`) |
| **Database** | None – all data is in CSV files and Python dictionaries |
| **Authentication** | None |
| **Admin Panel** | None |
| **API** | No REST API – only Flask form POST routes |
| **Caching** | None |
| **Task Queue** | None |

## 1.2 Current Workflow

Based on the [app.py](file:///Users/apple/Desktop/Bliraja%20Rag%20/baliraja-Agriculture-Portal/app/app.py) analysis:

```mermaid
sequenceDiagram
    participant U as Farmer/User
    participant F as Flask App
    participant M1 as RandomForest Model
    participant M2 as ResNet9 Model
    participant D as disease_dic / fertilizer_dic

    Note over U,D: Flow 1: Crop Recommendation
    U->>F: POST /crop-predict (N, P, K, pH, temp, humidity, rainfall)
    F->>M1: model.predict([[N, P, K, T, H, ph, rainfall]])
    M1-->>F: crop_name
    F-->>U: crop-result.html with prediction

    Note over U,D: Flow 2: Fertilizer Recommendation
    U->>F: POST /fertilizer-predict (N, P, K, cropname)
    F->>F: Read fertilizer.csv, compare nutrients
    F->>D: Lookup fertilizer_dic[key]
    F-->>U: fertilizer-result.html with HTML advice

    Note over U,D: Flow 3: Disease Detection
    U->>F: POST /disease-predict (image file)
    F->>M2: predict_image(img_bytes)
    M2-->>F: disease_class (e.g., 'Tomato___Late_blight')
    F->>D: Lookup disease_dic[disease_class]
    F-->>U: disease-result.html with HTML advice
```

## 1.3 Existing Modules

| Module | File | Purpose | Size |
|--------|------|---------|------|
| **Main Application** | [app.py](file:///Users/apple/Desktop/Bliraja%20Rag%20/baliraja-Agriculture-Portal/app/app.py) | Flask routes, model loading, prediction logic | 7KB |
| **Disease Model** | [model.py](file:///Users/apple/Desktop/Bliraja%20Rag%20/baliraja-Agriculture-Portal/app/utils/model.py) | ResNet9 CNN architecture (Conv→BN→ReLU blocks) | 1.4KB |
| **Disease Dictionary** | [disease.py](file:///Users/apple/Desktop/Bliraja%20Rag%20/baliraja-Agriculture-Portal/app/utils/disease.py) | 38 hardcoded disease entries with HTML-formatted cause & cure | 34KB |
| **Fertilizer Dictionary** | [fertilizer.py](file:///Users/apple/Desktop/Bliraja%20Rag%20/baliraja-Agriculture-Portal/app/utils/fertilizer.py) | 6 nutrient-imbalance entries (NHigh, Nlow, PHigh, Plow, KHigh, Klow) | 7KB |
| **Config** | [config.py](file:///Users/apple/Desktop/Bliraja%20Rag%20/baliraja-Agriculture-Portal/app/config.py) | Weather API key (OpenWeatherMap) | 52B |
| **Training Script** | [train_crop_model.py](file:///Users/apple/Desktop/Bliraja%20Rag%20/baliraja-Agriculture-Portal/train_crop_model.py) | Trains RandomForest on crop_recommendation.csv | 694B |
| **Templates** | templates/ | 10 Jinja2 HTML templates (layout, index, forms, results) | ~20KB |
| **Static Assets** | static/ | Bootstrap CSS, custom CSS, Font Awesome, images | ~5.4MB |

## 1.4 Current Data Flow

```mermaid
flowchart LR
    A["User Input<br/>(Form / Image)"] --> B["Flask Route<br/>(app.py)"]
    B --> C{"Input Type?"}
    C -->|"N,P,K,pH,T,H,rain"| D["RandomForest.pkl"]
    C -->|"N,P,K,crop"| E["fertilizer.csv → fertilizer_dic"]
    C -->|"Image"| F["ResNet9 .pth → disease_dic"]
    D --> G["Crop Name"]
    E --> H["Fertilizer Advice HTML"]
    F --> I["Disease Info HTML"]
    G --> J["Result Template"]
    H --> J
    I --> J
    J --> K["Browser"]
```

## 1.5 Where RAG Should Be Integrated

> [!IMPORTANT]
> RAG should be integrated at the **response generation layer** – replacing and augmenting the current **static Python dictionaries** ([disease.py](file:///Users/apple/Desktop/Bliraja%20Rag%20/baliraja-Agriculture-Portal/app/utils/disease.py) and [fertilizer.py](file:///Users/apple/Desktop/Bliraja%20Rag%20/baliraja-Agriculture-Portal/app/utils/fertilizer.py)) and adding entirely new knowledge-powered capabilities.

### Integration Points

| Integration Point | Current State | RAG Enhancement |
|---|---|---|
| **Disease Information** | 38 hardcoded HTML strings in `disease_dic` | Dynamic retrieval from agriculture knowledge base with rich, contextual, up-to-date information |
| **Fertilizer Advice** | 6 hardcoded HTML strings in `fertilizer_dic` | Context-aware advice retrieved from soil science documents, organic farming guides, and regional practices |
| **Crop Recommendation Context** | Returns only crop name ("rice", "mango") | RAG-augmented explanation with growing guides, seasonal advice, market insights from knowledge base |
| **New: General Agriculture Q&A** | Does not exist | Free-text question answering over agriculture knowledge base |
| **New: Government Schemes** | Does not exist | Retrieval from uploaded government scheme documents |
| **New: Pest Management** | Does not exist | Context-rich pest identification and treatment from research literature |

## 1.6 Why RAG Is Needed

### Current Limitations Identified from Code

1. **Static Knowledge**: [disease.py](file:///Users/apple/Desktop/Bliraja%20Rag%20/baliraja-Agriculture-Portal/app/utils/disease.py) contains only 38 disease entries. Real-world agriculture involves thousands of diseases, pests, and conditions.

2. **No Updates Without Code Changes**: Adding a new disease requires editing Python source code and redeploying the application.

3. **No Source Attribution**: Current hardcoded responses provide no citations or references to scientific literature.

4. **Limited Scope**: The fertilizer module ([fertilizer.py](file:///Users/apple/Desktop/Bliraja%20Rag%20/baliraja-Agriculture-Portal/app/utils/fertilizer.py)) only handles N/P/K imbalances (6 entries). It cannot address micronutrient deficiencies, organic alternatives, or region-specific advice.

5. **No Natural Language Interaction**: Users must fill forms with exact numeric values. There is no way to ask "My tomato leaves are turning yellow, what should I do?"

6. **Duplicate/Incorrect Data**: The disease dictionary has duplicate keys (e.g., `Corn_(maize)___healthy` appears twice at lines 139 and 183; `Grape___Leaf_blight_(Isariopsis_Leaf_Spot)` appears at lines 164 and 188 with different content).

7. **No Multilingual Support**: India's farmers speak 22+ official languages. Hardcoded English HTML cannot be adapted.

### What RAG Solves

- **Dynamic knowledge** that can be updated by admins without code deployment
- **Rich contextual answers** from thousands of documents
- **Source citations** for trust and verification
- **Scalable knowledge** – from 38 entries to unlimited documents
- **Natural language Q&A** capability
- **Multilingual** potential via embedding models

## 1.7 Which Modules Should Use RAG

| Module | Should Use RAG? | Reason |
|--------|:---:|--------|
| Disease Information (post-detection) | ✅ Yes | Replace static `disease_dic` with dynamic retrieval |
| Fertilizer Advice (post-analysis) | ✅ Yes | Replace static `fertilizer_dic` with contextual advice |
| Crop Recommendation (post-prediction) | ✅ Yes | Augment crop name with growing guides and context |
| New: Agriculture Q&A | ✅ Yes | Primary RAG use case – free-text knowledge retrieval |
| New: Government Schemes | ✅ Yes | Document retrieval for scheme eligibility and benefits |
| New: Pest Management | ✅ Yes | Knowledge-intensive domain requiring document retrieval |

## 1.8 Which Modules Should NOT Use RAG

| Module | Should NOT Use RAG | Reason |
|--------|:---:|--------|
| Disease Image Classification (ResNet9) | ❌ No | This is a computer vision task, not a knowledge retrieval task. The CNN model performs image classification. |
| Crop Prediction (RandomForest) | ❌ No | This is a tabular ML prediction task based on numerical features (N, P, K, pH, temperature, humidity, rainfall). |
| State/City Dropdown Logic | ❌ No | Static UI logic in `cities.js` for form selection. |
| Form Validation | ❌ No | Client-side validation – no knowledge retrieval needed. |

## 1.9 Expected Benefits

1. **10x–100x Knowledge Expansion**: From 44 static entries to thousands of documents
2. **Zero-Code Knowledge Updates**: Admin uploads a PDF → knowledge is immediately available
3. **Contextual Answers**: Region-specific, season-aware, crop-specific advice
4. **Source Citations**: Every answer cites its source documents for farmer trust
5. **Natural Language Interface**: Farmers can ask questions in their own words
6. **Reduced Maintenance**: No developer needed to update knowledge
7. **Multilingual Potential**: Embedding models support Hindi, Marathi, and other Indic languages
8. **Audit Trail**: Track what knowledge is served and when

## 1.10 Challenges

1. **Agriculture Domain Specificity**: General-purpose models may not understand farming terminology (e.g., "Kharif", "Rabi", "NPK ratio")
2. **Multilingual Documents**: Indian agriculture documents may be in Hindi, Marathi, or regional languages
3. **OCR Quality**: Scanned government circulars and scheme documents may have poor OCR quality
4. **Hardware Constraints**: Running LLMs locally requires GPU; may need quantized models
5. **Data Quality**: Agriculture advice must be accurate – hallucination is dangerous (wrong pesticide advice can destroy crops)
6. **Internet Connectivity**: Rural users may have limited bandwidth

## 1.11 Limitations

1. RAG cannot replace the ML models (ResNet9, RandomForest) – these perform classification/prediction, not knowledge retrieval
2. RAG quality is bounded by the quality of uploaded documents
3. Free LLMs may hallucinate more than proprietary models – guardrails are essential
4. Real-time weather data still requires API calls (OpenWeatherMap) – RAG is for static knowledge

## 1.12 Future Scalability Considerations

1. **Microservices Migration**: Current monolithic Flask app should eventually be split (API gateway + ML service + RAG service + Admin service)
2. **Multi-tenancy**: Support multiple agricultural cooperatives/organizations
3. **Mobile App**: Current Bootstrap 4 frontend needs a mobile-first redesign or companion app
4. **Offline Mode**: Edge deployment with smaller models for areas with poor connectivity
5. **Knowledge Graph**: Entities (crops, diseases, pests, chemicals) can be linked for better retrieval
6. **Feedback Loop**: User feedback on answer quality can improve retrieval ranking over time

---

# PART 2 – AGRICULTURE RAG USE CASES

## 2.1 Crop Recommendations

| Aspect | Detail |
|--------|--------|
| **Purpose** | Augment the RandomForest crop prediction with detailed growing guides, seasonal advice, market prices, and best practices |
| **Why RAG** | Current system returns only a crop name (e.g., "rice"). Farmers need growing schedules, seed varieties, water requirements, expected yield, and market information |
| **Document Types** | Agricultural extension guides (PDF), crop calendars (XLSX), ICAR bulletins (PDF), KVK advisories (DOCX), seed catalogues (PDF) |
| **Retrieval Strategy** | After RandomForest predicts crop → query knowledge base with `crop_name + region + season` → retrieve top-3 relevant documents → generate comprehensive growing guide |
| **Response Format** | Structured response: Recommended Crop → Growing Season → Seed Varieties → Water Requirements → Expected Yield → Market Price Range → Sources |

## 2.2 Fertilizer Recommendations

| Aspect | Detail |
|--------|--------|
| **Purpose** | Replace the 6-entry `fertilizer_dic` with comprehensive, context-aware soil amendment advice |
| **Why RAG** | Current system only detects N/P/K imbalance and gives generic advice. Cannot handle micronutrients (Zinc, Boron, Iron), organic alternatives, or crop-specific dosages |
| **Document Types** | Soil testing manuals (PDF), fertilizer application guides (PDF), organic farming SOPs (DOCX), state agriculture department recommendations (PDF) |
| **Retrieval Strategy** | Use detected nutrient imbalance + crop name + soil pH as query → hybrid search across fertilizer knowledge base → generate specific dosage and application timing advice |
| **Response Format** | Nutrient Analysis → Recommended Fertilizers (with brand names and dosages) → Application Schedule → Organic Alternatives → Precautions → Sources |

## 2.3 Soil Health Guidance

| Aspect | Detail |
|--------|--------|
| **Purpose** | Provide comprehensive soil health advice including testing procedures, amendment strategies, and long-term soil management |
| **Why RAG** | No soil health module exists. Soil management is complex – involves pH correction, organic matter improvement, microbiome health, erosion control |
| **Document Types** | Soil survey reports (PDF), soil testing lab manuals (PDF), government soil health card guidelines (PDF), composting guides (DOCX) |
| **Retrieval Strategy** | Query with soil parameters (pH, texture, organic carbon) + location → retrieve relevant soil management documents → generate actionable soil health plan |
| **Response Format** | Soil Analysis Summary → Health Score → Amendment Plan → Testing Schedule → Long-term Management Strategy → Sources |

## 2.4 Pest Management

| Aspect | Detail |
|--------|--------|
| **Purpose** | Comprehensive pest identification and Integrated Pest Management (IPM) advice |
| **Why RAG** | No pest management module exists. Pest identification and treatment requires region-specific, season-specific knowledge from multiple sources |
| **Document Types** | IPM guidelines (PDF), pesticide application manuals (PDF), biological control guides (DOCX), pest surveillance bulletins (PDF), CIBRC pesticide registration data (XLSX) |
| **Retrieval Strategy** | Query with crop name + pest symptoms/description + region → retrieve IPM strategies → prioritize biological control → chemical control as last resort |
| **Response Format** | Pest Identification → Damage Assessment → Biological Control Methods → Chemical Control (if needed, with dosage) → Prevention Strategy → Safety Precautions → Sources |

## 2.5 Disease Diagnosis Knowledge

| Aspect | Detail |
|--------|--------|
| **Purpose** | Augment the ResNet9 disease classification with comprehensive, research-backed disease management knowledge |
| **Why RAG** | Current `disease_dic` has 38 entries with basic HTML text. Real disease management requires detailed information about pathogen biology, environmental conditions, resistant varieties, fungicide schedules, and quarantine procedures |
| **Document Types** | Plant pathology textbooks (PDF), disease management guides (PDF), fungicide resistance action committee (FRAC) guidelines (PDF), research papers (PDF) |
| **Retrieval Strategy** | After ResNet9 classifies disease → query with `disease_name + crop + region` → retrieve detailed management protocols → generate comprehensive advice with citations |
| **Response Format** | Disease Identified → Pathogen Details → Favorable Conditions → Immediate Treatment → Long-term Management → Resistant Varieties → Chemical Control Schedule → Sources |

## 2.6 Weather Advisory Knowledge

| Aspect | Detail |
|--------|--------|
| **Purpose** | Provide weather-related farming advisories linked to current weather data |
| **Why RAG** | The project has a weather API key in [config.py](file:///Users/apple/Desktop/Bliraja%20Rag%20/baliraja-Agriculture-Portal/app/config.py) but no weather module is implemented. Weather advisories require domain knowledge about crop-weather interactions |
| **Document Types** | Agromet advisories (PDF), weather-based crop management guides (PDF), drought management plans (PDF), frost protection guides (DOCX) |
| **Retrieval Strategy** | Combine real-time weather data from API + query knowledge base with `weather_condition + crop + growth_stage` → generate actionable advisory |
| **Response Format** | Current Weather → Impact on Crops → Recommended Actions → Protective Measures → Duration of Advisory → Sources |

## 2.7 Irrigation Recommendations

| Aspect | Detail |
|--------|--------|
| **Purpose** | Water management and irrigation scheduling advice |
| **Why RAG** | No irrigation module exists. Water management is critical in Indian agriculture where 60% of farming is rainfed |
| **Document Types** | Drip/sprinkler irrigation manuals (PDF), crop water requirement tables (XLSX), watershed management guides (PDF), PMKSY scheme documents (PDF) |
| **Retrieval Strategy** | Query with crop + soil type + climate zone + water source → retrieve irrigation scheduling and method recommendations |
| **Response Format** | Crop Water Requirement → Irrigation Method → Schedule (frequency and duration) → Water Conservation Tips → Government Subsidy Eligibility → Sources |

## 2.8 Government Agriculture Schemes

| Aspect | Detail |
|--------|--------|
| **Purpose** | Help farmers discover and understand government subsidies, insurance, and support schemes |
| **Why RAG** | No scheme information module exists. India has 50+ central and state agriculture schemes that change frequently. This is a prime use case for RAG – document-heavy, frequently updated |
| **Document Types** | Government circulars (PDF, often scanned), scheme guidelines (PDF/DOCX), application forms (PDF), eligibility criteria documents (PDF), state agriculture department notifications (PDF) |
| **Retrieval Strategy** | Query with farmer_category + landholding_size + crop + state → filter by eligible schemes → retrieve scheme details and application process |
| **Response Format** | Scheme Name → Eligibility → Benefits → Application Process → Required Documents → Deadline → Contact Information → Sources |

## 2.9 Farming Best Practices

| Aspect | Detail |
|--------|--------|
| **Purpose** | General farming knowledge including crop rotation, intercropping, conservation agriculture, and organic farming |
| **Why RAG** | No best practices module exists. Farming practices vary by region, soil, and cropping system |
| **Document Types** | Extension bulletins (PDF), good agricultural practices (GAP) guides (PDF), organic certification standards (PDF), farm record keeping templates (XLSX) |
| **Retrieval Strategy** | Query with farming_system + region + crop → retrieve applicable best practices → rank by relevance and recency |
| **Response Format** | Practice Category → Description → Implementation Steps → Expected Benefits → Cost Estimate → Resources Needed → Sources |

## 2.10 Research Papers

| Aspect | Detail |
|--------|--------|
| **Purpose** | Make agricultural research accessible to extension workers and progressive farmers |
| **Why RAG** | Research papers contain the latest findings on crop varieties, pest resistance, and farming techniques. Currently, this knowledge is inaccessible to field users |
| **Document Types** | ICAR research papers (PDF), university theses (PDF), journal articles (PDF), conference proceedings (PDF) |
| **Retrieval Strategy** | Query with research topic + crop + geography → retrieve relevant paper abstracts and key findings → summarize in accessible language |
| **Response Format** | Research Finding → Key Results → Practical Implications → Methodology Summary → Full Citation → Link to Paper |

## 2.11 Standard Operating Procedures (SOPs)

| Aspect | Detail |
|--------|--------|
| **Purpose** | Standardized procedures for farming operations, quality control, and safety |
| **Why RAG** | SOPs are critical for commercial farming, food safety compliance, and organic certification |
| **Document Types** | Farm SOPs (PDF/DOCX), quality control checklists (XLSX), FSSAI compliance documents (PDF), GMP guides (PDF) |
| **Retrieval Strategy** | Query with operation_type + crop + certification_standard → retrieve applicable SOPs → present step-by-step procedures |
| **Response Format** | SOP Title → Scope → Prerequisites → Step-by-Step Procedure → Quality Checks → Record Requirements → Sources |

## 2.12 Product Catalogues

| Aspect | Detail |
|--------|--------|
| **Purpose** | Information about seeds, fertilizers, pesticides, and equipment from various manufacturers |
| **Why RAG** | Farmers need to compare products, understand specifications, and check compatibility |
| **Document Types** | Seed catalogues (PDF), fertilizer product sheets (PDF), pesticide labels (PDF), equipment brochures (PDF) |
| **Retrieval Strategy** | Query with product_category + crop + purpose → retrieve matching products → compare specifications |
| **Response Format** | Product Name → Manufacturer → Specifications → Application Rate → Compatibility → Price Range → Where to Buy → Sources |

## 2.13 Equipment Manuals

| Aspect | Detail |
|--------|--------|
| **Purpose** | Operation, maintenance, and troubleshooting guides for farming equipment |
| **Why RAG** | Equipment manuals are long, technical documents. RAG enables asking specific questions like "How to adjust seed spacing on XYZ planter?" |
| **Document Types** | Equipment user manuals (PDF), maintenance schedules (PDF), troubleshooting guides (PDF), spare parts catalogues (PDF) |
| **Retrieval Strategy** | Query with equipment_name/model + issue_description → retrieve relevant manual sections → present specific instructions |
| **Response Format** | Equipment → Issue/Topic → Step-by-Step Instructions → Diagrams/References → Safety Warnings → Sources |

## 2.14 FAQs & User Manuals

| Aspect | Detail |
|--------|--------|
| **Purpose** | Frequently asked questions about the portal itself and general agriculture queries |
| **Why RAG** | Reduces support burden by auto-answering common questions |
| **Document Types** | FAQ documents (MD/TXT), user guides (PDF/DOCX), help articles (MD) |
| **Retrieval Strategy** | Direct semantic search against FAQ knowledge base → high-confidence threshold for direct answers |
| **Response Format** | Question → Direct Answer → Related Topics → Sources |

## 2.15 Expert Recommendations

| Aspect | Detail |
|--------|--------|
| **Purpose** | Curated advice from agriculture experts, extension officers, and experienced farmers |
| **Why RAG** | Expert knowledge is often tacit and region-specific. Capturing and retrieving it adds immense value |
| **Document Types** | Expert interview transcripts (DOCX), advisory notes (PDF), KVK recommendations (PDF), farmer success stories (DOCX) |
| **Retrieval Strategy** | Query with topic + crop + region → prioritize expert recommendations → present with expert attribution |
| **Response Format** | Expert Name/Organization → Recommendation → Context → Conditions → Expected Outcome → Sources |

## 2.16 Agricultural Regulations

| Aspect | Detail |
|--------|--------|
| **Purpose** | Regulatory compliance for pesticide use, organic certification, export standards, and food safety |
| **Why RAG** | Regulations are complex, frequently updated, and critical for legal compliance |
| **Document Types** | Insecticides Act documents (PDF), FSSAI standards (PDF), APEDA export guidelines (PDF), organic certification rules (PDF) |
| **Retrieval Strategy** | Query with regulation_type + product/activity → retrieve applicable regulations → present in simplified language with legal references |
| **Response Format** | Regulation → Applicable To → Requirements → Compliance Steps → Penalties for Non-Compliance → Sources |

## 2.17 Seasonal Crop Guidance

| Aspect | Detail |
|--------|--------|
| **Purpose** | Season-specific crop planning including Kharif, Rabi, and Zaid crop calendars |
| **Why RAG** | Crop planning varies by season, region, and climate zone. Current system has no temporal awareness |
| **Document Types** | Crop calendars (XLSX/PDF), seasonal advisories (PDF), weather forecasts (PDF), sowing/harvesting guides (PDF) |
| **Retrieval Strategy** | Query with current_month + region + soil_type → retrieve seasonal crop recommendations and activity calendar |
| **Response Format** | Season → Recommended Crops → Sowing Window → Key Activities Timeline → Weather Considerations → Sources |

---

# PART 3 – KNOWLEDGE BASE MANAGEMENT

## 3.1 Supported Upload Formats

| Format | MIME Type | Parser | OCR Required |
|--------|-----------|--------|:---:|
| PDF | `application/pdf` | PyMuPDF (fitz) | If scanned → Yes |
| DOCX | `application/vnd.openxmlformats-officedocument.wordprocessingml.document` | python-docx | No |
| PPTX | `application/vnd.openxmlformats-officedocument.presentationml.presentation` | python-pptx | No |
| XLSX | `application/vnd.openxmlformats-officedocument.spreadsheetml.sheet` | openpyxl | No |
| CSV | `text/csv` | pandas | No |
| TXT | `text/plain` | Built-in | No |
| Markdown | `text/markdown` | markdown-it | No |
| Images | `image/png`, `image/jpeg`, `image/tiff` | - | Yes (Tesseract/EasyOCR) |
| Scanned PDF | `application/pdf` | PyMuPDF + OCR | Yes |
| ZIP | `application/zip` | zipfile → recursive | Depends on contents |

## 3.2 Complete Ingestion Workflow

```mermaid
flowchart TD
    A["📤 Admin Upload"] --> B["✅ Validation Layer"]
    B --> B1["File Size Check<br/>(max 50MB)"]
    B1 --> B2["Extension Whitelist<br/>(.pdf,.docx,.pptx,.xlsx,.csv,.txt,.md,.png,.jpg,.tiff,.zip)"]
    B2 --> B3["MIME Type Validation<br/>(python-magic)"]
    B3 --> B4["File Signature Validation<br/>(magic bytes header)"]
    
    B4 --> C["🛡️ Security Layer"]
    C --> C1["Virus Scan<br/>(Optional ClamAV)"]
    C1 --> C2["File Sanitization<br/>(remove macros/scripts)"]
    
    C2 --> D{"🔍 OCR Required?"}
    D -->|"Scanned PDF / Image"| E["OCR Processing<br/>(EasyOCR / Tesseract)"]
    D -->|"Native Digital"| F["Direct Parsing"]
    E --> F
    
    F --> G["📄 Parsing"]
    G --> G1["Text Extraction"]
    G1 --> G2["Table Extraction<br/>(camelot/tabula)"]
    G2 --> G3["Image Extraction"]
    
    G3 --> H["🧹 Cleaning"]
    H --> H1["Remove Headers/Footers"]
    H1 --> H2["Normalize Whitespace"]
    H2 --> H3["Fix Encoding"]
    H3 --> H4["Remove Boilerplate"]
    
    H4 --> I["📊 Metadata Extraction"]
    I --> I1["Title, Author, Date"]
    I1 --> I2["Language Detection<br/>(lingua-py)"]
    I2 --> I3["Category Classification"]
    I3 --> I4["Agriculture Domain Tags"]
    
    I4 --> J["✂️ Chunking"]
    J --> J1["Recursive Character Splitting"]
    J1 --> J2["Chunk Size: 512 tokens"]
    J2 --> J3["Overlap: 64 tokens"]
    J3 --> J4["Metadata Enrichment per Chunk"]
    
    J4 --> K["🔢 Embedding Generation"]
    K --> K1["Google AI Studio API<br/>(text-embedding-004)"]
    
    K1 --> L["💾 Storage"]
    L --> L1["Vector DB<br/>(Qdrant)"]
    L --> L2["Metadata DB<br/>(PostgreSQL)"]
    
    L1 --> M["✅ Ready for Retrieval"]
    L2 --> M
```

## 3.3 Duplicate Detection

```mermaid
flowchart LR
    A["New Document"] --> B["Compute SHA-256 Hash"]
    B --> C{"Exact Hash<br/>Match?"}
    C -->|Yes| D["Reject: Exact Duplicate"]
    C -->|No| E["Compute SimHash<br/>(text fingerprint)"]
    E --> F{"SimHash Distance<br/>< threshold?"}
    F -->|Yes| G["Flag: Near-Duplicate<br/>Prompt Admin Decision"]
    F -->|No| H["Accept: Unique Document"]
```

**Implementation Details**:
- **Level 1 – Exact Duplicate**: SHA-256 hash of file binary content stored in PostgreSQL. O(1) lookup.
- **Level 2 – Near-Duplicate**: SimHash (or MinHash) of extracted text. Hamming distance < 3 flags potential duplicate.
- **Level 3 – Semantic Duplicate**: After embedding, check cosine similarity against existing document embeddings. If avg similarity > 0.95 → flag as semantic duplicate.

## 3.4 Versioning

| Feature | Implementation |
|---------|----------------|
| **Version Number** | Auto-incremented integer per document (v1, v2, v3...) |
| **Version Storage** | All versions retained in object storage; only latest active in vector DB |
| **Rollback** | Admin can activate any previous version → re-indexes that version's chunks |
| **Diff View** | Text diff between versions shown in admin panel |
| **Metadata** | Each version stores: uploader, timestamp, change_description, file_hash |

## 3.5 Re-indexing

**Triggers for Re-indexing**:
1. Manual: Admin clicks "Re-index" on a document or collection
2. Embedding model upgrade: When switching to a better embedding model
3. Chunking strategy change: When adjusting chunk size/overlap
4. Corruption recovery: After detecting index inconsistencies

**Process**: Delete existing chunks from vector DB → Re-parse document → Re-chunk → Re-embed → Insert new chunks

## 3.6 Update & Delete Document

- **Update**: Upload new version → runs through full pipeline → replaces old chunks in vector DB → old version archived
- **Delete**: Soft-delete by default (marks `is_active = false`) → chunks removed from vector DB → hard-delete after 30-day retention
- **Cascade**: Deleting a document removes all its chunks from the vector DB, all versions from storage, and all metadata from PostgreSQL

## 3.7 Background Processing

- **Task Queue**: Celery with Redis broker
- **Worker Pool**: Configurable (default: 2 workers for document processing)
- **Status Tracking**: Every document has a `processing_status` enum: `UPLOADED → VALIDATING → SCANNING → OCR → PARSING → CHUNKING → EMBEDDING → INDEXED → FAILED`
- **Progress**: Percentage completion stored and updated per stage

## 3.8 Failure Recovery

| Failure Point | Recovery Strategy |
|---------------|-------------------|
| Upload interrupted | Client-side chunked upload with resume capability |
| Validation fails | Document rejected with specific error message; admin notified |
| Virus detected | Document quarantined; admin alerted; never processed further |
| OCR fails | Document marked as `OCR_FAILED`; admin can retry with different OCR settings |
| Parsing fails | Document marked as `PARSE_FAILED`; raw text stored for manual review |
| Embedding fails | Retry up to 3 times with exponential backoff; then mark as `EMBEDDING_FAILED` |
| Vector DB down | Queue embeddings in Redis; process when DB recovers (circuit breaker pattern) |

---

# PART 4 – ADMIN PANEL ARCHITECTURE

## 4.1 Pages

### 4.1.1 Dashboard

**Purpose**: High-level overview of the knowledge base health and system status.

**Contents**:
- Total documents uploaded (by status: indexed, processing, failed)
- Total chunks in vector DB
- Storage used
- Recent activity feed (last 20 actions)
- Processing queue status (pending / in-progress / completed / failed)
- System health indicators (Vector DB status, worker status, disk usage)
- Charts: documents added over time, queries per day, most queried topics

### 4.1.2 Upload Documents

**Purpose**: Interface for uploading new documents to the knowledge base.

**Contents**:
- Drag-and-drop file upload area (with multi-file support)
- File format validation feedback (inline)
- Metadata form per upload: title (auto-extracted), category (dropdown), tags (autocomplete), description, language
- Bulk upload via ZIP option
- Upload progress bar with real-time status updates via WebSocket

### 4.1.3 Knowledge Base

**Purpose**: Browse, search, filter, and manage all documents in the knowledge base.

**Contents**:
- Paginated document list with columns: Title, Category, Status, Version, Upload Date, Size, Chunks, Actions
- Filters: by category, status, date range, tags, uploader
- Search: full-text search across document titles and metadata
- Bulk actions: delete, re-index, change category, export
- Sort by any column

### 4.1.4 Document Details

**Purpose**: Detailed view of a single document and its processing results.

**Contents**:
- Document metadata (title, author, date, category, tags, language, file hash)
- Processing timeline (each stage with timestamp and duration)
- Chunk preview (show first 5 chunks with their metadata)
- Version history with diff view
- Download original file
- Actions: edit metadata, re-index, delete, create new version
- Retrieval analytics: how often this document's chunks are retrieved

### 4.1.5 Re-index

**Purpose**: Manage re-indexing operations for individual documents or entire collections.

**Contents**:
- Re-index single document by ID
- Bulk re-index by category or date range
- Re-index all (full knowledge base rebuild)
- Re-index configuration: chunk size, overlap, embedding model selection
- Re-index history log
- Estimated time and resource impact

### 4.1.6 Processing Queue

**Purpose**: Monitor real-time document processing pipeline.

**Contents**:
- Active processing jobs with progress bars
- Queued jobs (pending)
- Completed jobs (last 100)
- Failed jobs with error details and retry button
- Worker status (active/idle/crashed)
- Processing metrics: average time per document, throughput

### 4.1.7 Logs

**Purpose**: System logs for debugging and auditing.

**Contents**:
- Filterable log viewer (by level: INFO, WARNING, ERROR, CRITICAL)
- Filter by component: upload, parsing, OCR, embedding, retrieval, API
- Date range filter
- Log export (CSV/JSON)
- Error log with stack traces

### 4.1.8 Settings

**Purpose**: System configuration.

**Contents**:
- **Chunking Settings**: chunk size, overlap, strategy selection
- **Embedding Settings**: model selection, batch size
- **Retrieval Settings**: top-K, similarity threshold, reranking model
- **LLM Settings**: model selection, temperature, max tokens, system prompt template
- **Storage Settings**: max file size, retention policy, backup schedule
- **Security Settings**: allowed file types, virus scan toggle, PII detection toggle
- **User Management**: admin accounts, roles, API keys

## 4.2 Recommended URL Structure

To ensure a seamless, unified user and administrative experience, the full-stack FastAPI application will adopt the following URL routing structure:

### Public Farmer Portal (User-Facing Pages)
*   `/` - Portal Home / Dashboard
*   `/crop` - Crop Recommendation Service (Tabular form + RAG context)
*   `/fertilizer` - Fertilizer Advisory Service (Tabular form + RAG context)
*   `/disease` - Plant Disease Detection Service (Image upload + RAG advice)

### AI Assistant (User-Facing RAG Chat Widget)
*   No separate public HTML page. Served as a floating UI widget loaded on every page under `/` (circular floating widget, click to expand to a right-side panel, left side retains page content).
*   Internal API: `POST /api/chat` - Handles chat queries and responds with streaming text + citations.

### Admin Panel (Admin-Only Pages)
All admin routes are served under `/admin` and protected by JWT authentication:
*   `/admin/login` - Admin Login page
*   `/admin/dashboard` - Knowledge base statistics and system health dashboard
*   `/admin/upload` - Drag-and-drop document upload interface
*   `/admin/documents` - Knowledge base document grid (Search, edit, filter, delete)
*   `/admin/reindex` - Manual/bulk re-indexing controls
*   `/admin/logs` - Live application system logs viewer
*   `/admin/settings` - Global chunking, embedding, reranker, and LLM configuration

---

## 4.3 Backend APIs

### Document Management APIs

| Method | Endpoint | Purpose |
|--------|----------|---------|
| POST | `/api/v1/admin/documents/upload` | Upload document(s) |
| GET | `/api/v1/admin/documents` | List all documents (paginated, filtered) |
| GET | `/api/v1/admin/documents/{id}` | Get document details |
| PUT | `/api/v1/admin/documents/{id}` | Update document metadata |
| DELETE | `/api/v1/admin/documents/{id}` | Soft-delete document |
| POST | `/api/v1/admin/documents/{id}/reindex` | Re-index single document |
| POST | `/api/v1/admin/documents/bulk-reindex` | Bulk re-index |
| GET | `/api/v1/admin/documents/{id}/chunks` | Get chunks for a document |
| GET | `/api/v1/admin/documents/{id}/versions` | Get version history |
| POST | `/api/v1/admin/documents/{id}/versions/{vid}/activate` | Activate a version |

### Processing APIs

| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET | `/api/v1/admin/processing/queue` | Get processing queue status |
| GET | `/api/v1/admin/processing/jobs/{id}` | Get job details |
| POST | `/api/v1/admin/processing/jobs/{id}/retry` | Retry failed job |
| DELETE | `/api/v1/admin/processing/jobs/{id}` | Cancel processing job |

### RAG Query APIs (User-facing)

| Method | Endpoint | Purpose |
|--------|----------|---------|
| POST | `/api/chat` | Submit a RAG query from the floating assistant widget |
| POST | `/api/v1/query/crop-context` | Get RAG context for crop recommendation |
| POST | `/api/v1/query/disease-context` | Get RAG context for disease result |
| POST | `/api/v1/query/fertilizer-context` | Get RAG context for fertilizer result |
| GET | `/api/v1/query/history` | Get query history |
| POST | `/api/v1/feedback` | Submit feedback on an answer |

### System APIs

| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET | `/api/v1/admin/dashboard/stats` | Dashboard statistics |
| GET | `/api/v1/admin/system/health` | System health check |
| GET | `/api/v1/admin/logs` | Fetch logs (paginated, filtered) |
| GET | `/api/v1/admin/settings` | Get current settings |
| PUT | `/api/v1/admin/settings` | Update settings |

## 4.4 Database Schema

```mermaid
erDiagram
    documents {
        uuid id PK
        varchar title
        varchar original_filename
        varchar file_path
        varchar file_hash_sha256
        varchar mime_type
        bigint file_size_bytes
        int current_version
        varchar category
        varchar[] tags
        varchar language
        varchar processing_status
        float processing_progress
        varchar uploaded_by FK
        timestamp created_at
        timestamp updated_at
        boolean is_active
    }
    
    document_versions {
        uuid id PK
        uuid document_id FK
        int version_number
        varchar file_path
        varchar file_hash_sha256
        varchar change_description
        varchar uploaded_by FK
        timestamp created_at
        boolean is_active
    }
    
    chunks {
        uuid id PK
        uuid document_id FK
        int document_version
        int chunk_index
        text content
        int token_count
        jsonb metadata
        varchar vector_id
        timestamp created_at
    }
    
    processing_jobs {
        uuid id PK
        uuid document_id FK
        varchar job_type
        varchar status
        float progress
        jsonb error_details
        timestamp started_at
        timestamp completed_at
        int retry_count
    }
    
    query_logs {
        uuid id PK
        text query_text
        jsonb retrieved_chunk_ids
        jsonb reranked_chunk_ids
        text generated_answer
        float confidence_score
        varchar user_id FK
        timestamp created_at
        int response_time_ms
    }
    
    feedback {
        uuid id PK
        uuid query_log_id FK
        int rating
        text comment
        varchar user_id FK
        timestamp created_at
    }
    
    admin_users {
        uuid id PK
        varchar email
        varchar password_hash
        varchar role
        timestamp created_at
        timestamp last_login
        boolean is_active
    }
    
    system_settings {
        varchar key PK
        jsonb value
        timestamp updated_at
        varchar updated_by FK
    }
    
    documents ||--o{ document_versions : "has versions"
    documents ||--o{ chunks : "contains"
    documents ||--o{ processing_jobs : "has jobs"
    query_logs ||--o{ feedback : "receives"
    admin_users ||--o{ documents : "uploads"
```

## 4.4 Authentication and Authorization

| Aspect | Implementation |
|--------|----------------|
| **Method** | JWT (JSON Web Tokens) with refresh tokens |
| **Library** | `python-jose` + `passlib[bcrypt]` |
| **Roles** | `super_admin` (full access), `admin` (manage documents), `viewer` (read-only dashboard) |
| **Token Expiry** | Access token: 30 minutes, Refresh token: 7 days |
| **Password Policy** | Minimum 12 chars, must include uppercase, lowercase, number, special char |
| **Rate Limiting** | Login: 5 attempts per 15 minutes per IP |
| **API Keys** | For programmatic access (e.g., automated document upload scripts) |
| **Session Management** | Server-side session blacklist for logout/revocation |

---

# PART 5 – DOCUMENT PROCESSING PIPELINE

## 5.1 Stage 1: File Validation

**Purpose**: Ensure uploaded file meets basic requirements before any processing.

| Check | Details | Failure Action |
|-------|---------|----------------|
| File Size | Max 50MB per file (configurable) | Reject with `FILE_TOO_LARGE` |
| Extension | Whitelist: `.pdf, .docx, .pptx, .xlsx, .csv, .txt, .md, .png, .jpg, .jpeg, .tiff, .zip` | Reject with `INVALID_EXTENSION` |
| Filename | Sanitize (remove special chars, limit length to 255) | Auto-sanitize |
| Empty File | Check file size > 0 bytes | Reject with `EMPTY_FILE` |

## 5.2 Stage 2: MIME Validation

**Purpose**: Verify the actual content type matches the declared extension.

**Implementation**: `python-magic` library reads the file header to determine MIME type.

```python
import magic
mime = magic.from_buffer(file_bytes, mime=True)
# Validate: mime_type matches expected for file extension
```

**Why separate from extension check?**: A malicious file could be renamed from `malware.exe` to `document.pdf`. MIME validation catches this.

## 5.3 Stage 3: File Signature Validation

**Purpose**: Deep validation by checking magic bytes at the file header.

| Format | Magic Bytes (Hex) |
|--------|-------------------|
| PDF | `25 50 44 46` (`%PDF`) |
| DOCX/XLSX/PPTX (ZIP-based) | `50 4B 03 04` (`PK`) |
| PNG | `89 50 4E 47` |
| JPEG | `FF D8 FF` |
| TIFF | `49 49 2A 00` or `4D 4D 00 2A` |
| ZIP | `50 4B 03 04` |

**Why separate from MIME?**: MIME detection uses libmagic heuristics which can be spoofed. Magic byte validation is deterministic.

## 5.4 Stage 4: Virus Scan (Optional)

**Purpose**: Scan uploaded files for malware before processing.

**Implementation**: ClamAV open-source antivirus via `clamd` Python client.

> [!NOTE]
> ClamAV virus scanning is optional and not required for local/MVP development. It can be disabled by setting `ENABLE_CLAMAV=false` in the environment variables.

```python
import clamd
cd = clamd.ClamdUnixSocket()
result = cd.scan(file_path)
# result: {'/path/to/file': ('OK',)} or {'/path/to/file': ('FOUND', 'Malware.Name')}
```

**On detection**: File quarantined → admin alerted → processing halted → audit log entry.

## 5.5 Stage 5: OCR

**Purpose**: Extract text from scanned PDFs and images.

**When triggered**: 
- All image files (.png, .jpg, .tiff) → always OCR
- PDF files → check if text-extractable. If `len(page.get_text()) < 50` for a page, classify as scanned → apply OCR

**Implementation**:

| Tool | Use Case | Accuracy | Speed |
|------|----------|----------|-------|
| **EasyOCR** (recommended) | Hindi + English text from scanned documents | High for Indic scripts | Moderate |
| **Tesseract** (fallback) | English-dominant documents | High for English | Fast |
| **Surya** (optional upgrade) | Layout-aware OCR for complex documents | Very High | Slower |

**Pre-processing** (before OCR):
- Deskew (straighten tilted scans)
- Binarization (convert to black/white)
- Noise removal
- Resolution normalization (300 DPI)

## 5.6 Stage 6: Parser

**Purpose**: Extract structured text from each document format.

| Format | Parser | Key Features |
|--------|--------|-------------|
| PDF | PyMuPDF (fitz) | Text extraction with layout preservation, page-level extraction, image extraction |
| DOCX | python-docx | Paragraph-level extraction, preserves headings/styles, table extraction |
| PPTX | python-pptx | Slide-level extraction, speaker notes, text from shapes |
| XLSX | openpyxl | Sheet-by-sheet extraction, cell data with headers, formula resolution |
| CSV | pandas | Column-aware parsing, encoding detection |
| TXT | Built-in | UTF-8 with fallback encoding detection (chardet) |
| Markdown | markdown-it-py | AST-based parsing preserving structure |

## 5.7 Stage 7: Cleaning

**Purpose**: Remove noise and normalize text for consistent chunking and embedding.

**Operations**:
1. **Remove headers/footers**: Detect repeating text across pages (e.g., "Page X of Y", "Confidential")
2. **Remove boilerplate**: Standard disclaimers, copyright notices
3. **Normalize whitespace**: Multiple spaces → single space, normalize line endings
4. **Fix encoding**: Handle mojibake (e.g., `â€™` → `'`)
5. **Remove control characters**: Non-printable ASCII
6. **Normalize Unicode**: NFKC normalization for consistent text representation
7. **Merge hyphenated line breaks**: `agri-\nculture` → `agriculture`

## 5.8 Stage 8: Normalization

**Purpose**: Standardize text format for consistent processing.

**Operations**:
1. Convert all text to UTF-8
2. Lowercase normalization for search indices (keep original for display)
3. Number normalization (e.g., `1,00,000` → `100000` for Indian number format)
4. Date normalization (various Indian date formats → ISO 8601)
5. Unit normalization (e.g., `hectare`, `ha`, `hectares` → standardized form)

## 5.9 Stage 9: Metadata Extraction

**Purpose**: Extract and enrich document metadata for filtering and retrieval.

| Metadata Field | Source | Method |
|---------------|--------|--------|
| Title | Document properties / first heading | Regex + heuristics |
| Author | Document properties | File metadata |
| Creation Date | Document properties | File metadata |
| Page Count | Parser | Count during parsing |
| Word Count | Post-cleaning text | Token counting |
| Language | Cleaned text | `lingua-py` library |
| Category | Cleaned text + title | Keyword-based classification or lightweight classifier |
| Agriculture Tags | Cleaned text | Agriculture-domain NER / keyword extraction |
| Source Organization | Document properties + text | Regex patterns |

## 5.10 Stage 10: Language Detection

**Purpose**: Identify document language for appropriate processing and retrieval.

**Implementation**: `lingua-py` with focus on Indic languages.

**Supported Languages** (priority for Indian agriculture):
English, Hindi, Marathi, Tamil, Telugu, Kannada, Bengali, Gujarati, Punjabi, Malayalam

**Multi-language documents**: If multiple languages detected → tag as "multilingual" → chunk boundaries aligned to language switches.

## 5.11 Stage 11: Table Extraction

**Purpose**: Extract tabular data (nutrient tables, price lists, scheme details) while preserving structure.

**Implementation**:
- **PDF tables**: `camelot-py` (lattice and stream modes) or `tabula-py`
- **DOCX/XLSX tables**: Native parser support
- **Representation**: Tables converted to Markdown format for embedding (preserves structure better than flattening to text)

```
| Crop | N (kg/ha) | P (kg/ha) | K (kg/ha) |
|------|-----------|-----------|-----------|
| Rice | 120       | 60        | 40        |
| Wheat| 150       | 60        | 40        |
```

## 5.12 Stage 12: Image Extraction

**Purpose**: Extract embedded images from documents (diagrams, charts, disease photos).

**Implementation**: 
- PyMuPDF extracts images with `page.get_images()`
- Images stored in object storage with reference metadata
- Optional: Image captioning via BLIP-2 or similar free model for searchability

## 5.13 Stage 13: PII Detection

**Purpose**: Detect and optionally redact Personally Identifiable Information.

**Implementation**: `presidio-analyzer` (Microsoft open-source) or regex-based detection.

**Entities**: Phone numbers, Aadhaar numbers, PAN numbers, email addresses, bank account numbers.

**Action**: Flag document with PII warning → Admin decides to redact or proceed.

## 5.14 Stage 14: Chunking

(Detailed in Part 6)

## 5.15 Stage 15: Embedding Generation

(Detailed in Part 7)

## 5.16 Stage 16: Vector Storage

(Detailed in Part 8)

---

# PART 6 – CHUNKING STRATEGY

## 6.1 Strategy Comparison

| Strategy | Description | Pros | Cons | Agriculture Suitability |
|----------|-------------|------|------|:-----------------------:|
| **Fixed Chunking** | Split by character count (e.g., 500 chars) | Simple, fast, deterministic | Breaks mid-sentence, loses context | ⭐⭐ Low |
| **Recursive Chunking** | Split by hierarchy: paragraphs → sentences → characters | Respects text structure, configurable | May create uneven chunks | ⭐⭐⭐⭐ High |
| **Semantic Chunking** | Split at semantic boundaries using embedding similarity | Preserves semantic coherence | Slow (requires embedding per sentence), expensive | ⭐⭐⭐ Medium |
| **Markdown Chunking** | Split by markdown headers (H1, H2, H3) | Great for structured documents | Only works with markdown/HTML-structured documents | ⭐⭐⭐ Medium |
| **Parent-Child Chunking** | Large parent chunks with smaller child chunks for retrieval | Retrieves child, feeds parent to LLM for full context | Complex implementation, more storage | ⭐⭐⭐⭐⭐ Very High |
| **Hierarchical Chunking** | Multi-level chunks (document → section → paragraph → sentence) | Flexible retrieval at multiple granularities | Complex implementation, index management | ⭐⭐⭐⭐ High |
| **Agentic Chunking** | LLM-based chunking that understands content boundaries | Highest quality boundaries | Very slow, expensive (requires LLM per document), not practical at scale | ⭐⭐ Low (cost) |

## 6.2 Recommended Approach: Recursive + Parent-Child Hybrid

For the Baliraja project, I recommend **Recursive Character Text Splitting with Parent-Child enrichment**.

### Why This Combination?

1. **Agriculture documents are semi-structured**: Extension bulletins have headings, numbered lists, tables. Recursive splitting respects this structure.
2. **Context window utilization**: Child chunks (512 tokens) are embedded for precise retrieval. Parent chunks (2048 tokens) are fed to the LLM for full context.
3. **Practical**: No LLM required for chunking (unlike agentic), fast enough for batch processing.

### Configuration

| Parameter | Child Chunk | Parent Chunk |
|-----------|-------------|--------------|
| **Size** | 512 tokens (~2048 characters) | 2048 tokens (~8192 characters) |
| **Overlap** | 64 tokens (~256 characters) | 128 tokens (~512 characters) |
| **Separators** | `["\n\n", "\n", ". ", " ", ""]` (in priority order) | `["\n\n\n", "\n\n"]` |
| **Strip Whitespace** | Yes | Yes |

### Why 512 tokens for child chunks?

1. Google's text-embedding-004 supports up to 2048 tokens but performs optimally on focused 512-token inputs for retrieval tasks
2. Agriculture paragraphs (disease description, fertilizer advice) typically fit in 300-600 tokens
3. Small enough for precise retrieval, large enough to contain a complete concept

### Metadata Strategy per Chunk

Every chunk carries rich metadata for filtering:

```json
{
  "chunk_id": "uuid",
  "document_id": "uuid",
  "document_title": "Rice Cultivation Guide - Maharashtra",
  "chunk_index": 5,
  "parent_chunk_id": "uuid",
  "total_chunks": 42,
  "page_number": 3,
  "section_heading": "Fertilizer Application",
  "category": "crop_management",
  "tags": ["rice", "fertilizer", "kharif", "maharashtra"],
  "language": "en",
  "source_organization": "Maharashtra Agriculture Department",
  "publication_date": "2025-06-15",
  "token_count": 487,
  "has_table": true,
  "has_image_reference": false
}
```

### Parent-Child Relationship

```mermaid
graph TD
    subgraph "Parent Chunk (2048 tokens)"
        P["Section: Fertilizer Application for Rice<br/>Full context including introduction,<br/>dosage table, and application timing"]
    end
    
    subgraph "Child Chunks (512 tokens each)"
        C1["Introduction to fertilizer needs"]
        C2["NPK dosage table and rates"]
        C3["Application timing and methods"]
        C4["Organic alternatives"]
    end
    
    P --> C1
    P --> C2
    P --> C3
    P --> C4
    
    style P fill:#2d5a27,color:#fff
    style C1 fill:#4a7c3f,color:#fff
    style C2 fill:#4a7c3f,color:#fff
    style C3 fill:#4a7c3f,color:#fff
    style C4 fill:#4a7c3f,color:#fff
```

**Retrieval flow**: Embed query → search child chunks → find matching children → retrieve their parent chunks → feed parents to LLM.

### Advantages

1. Precise retrieval via small child chunks
2. Rich context via large parent chunks
3. Respects document structure via recursive splitting
4. Metadata enables filtering before vector search (e.g., filter by crop, category)
5. Compatible with all embedding models

### Limitations

1. ~2x storage overhead (both parent and child chunks stored)
2. Parent-child ID mapping adds complexity
3. Parent chunk boundaries may occasionally split a logical section

---

# PART 7 – EMBEDDING MODELS (FREE API)

## 7.1 Model Comparison

| Model | Dimensions | Max Tokens | MTEB Score | Multilingual | Agriculture Suitability | Hosting | Cost |
|-------|:----------:|:----------:|:----------:|:------------:|:----------------------:|:-------:|:----:|
| **Google AI Studio – text-embedding-004** | 768 | 2048 | 66.3 | ✅ 100+ langs (Hindi, Marathi ✅) | ⭐⭐⭐⭐⭐ | Cloud API (Free tier) | Free (1,500 RPM) |
| BAAI/bge-m3 | 1024 | 8192 | 68.2 | ✅ 100+ langs | ⭐⭐⭐⭐⭐ | Self-hosted (~2.2GB RAM) | Free (local) |
| nomic-ai/nomic-embed-text-v2-moe | 768 | 8192 | 67.5 | ✅ Multi | ⭐⭐⭐⭐ | Self-hosted (~560MB RAM) | Free (local) |
| OpenAI – text-embedding-3-small | 1536 | 8191 | 62.3 | ✅ Multi | ⭐⭐⭐⭐ | Cloud API | $0.02/1M tokens |
| Cohere – embed-v4.0 | 1024 | 512 | 67.8 | ✅ 100+ langs | ⭐⭐⭐⭐ | Cloud API | Free trial limited |
| jinaai/jina-embeddings-v3 | 1024 | 8192 | 66.7 | ✅ 89 langs | ⭐⭐⭐⭐ | Self-hosted (~2.1GB RAM) | Free (local) |
| sentence-transformers/all-MiniLM-L6-v2 | 384 | 256 | 56.3 | ❌ English only | ⭐⭐ | Self-hosted (~90MB RAM) | Free (local) |

## 7.2 Recommendation: Google AI Studio – text-embedding-004

### Why text-embedding-004 via Google AI Studio API?

1. **Free API**: Google AI Studio provides a generous free tier (1,500 requests per minute) – no local model hosting required.
2. **High-Quality Multilingual Embeddings**: Supports 100+ languages including Hindi, Marathi, Tamil, Telugu – critical for Indian agriculture documents.
3. **768 Dimensions**: Good balance of quality and storage efficiency in Qdrant.
4. **No Infrastructure Overhead**: No GPU, no large RAM allocation, no model download/management. API call only.
5. **Mature Ecosystem**: Supported by LangChain, LlamaIndex, and easy to integrate via the `google-genai` Python SDK.
6. **Agriculture Suitability**: Trained on diverse multilingual web corpus; handles technical agriculture terminology well.
7. **Task Type Support**: Supports `RETRIEVAL_DOCUMENT` and `RETRIEVAL_QUERY` task types for optimized embedding generation.

### API Configuration

```python
import google.generativeai as genai

genai.configure(api_key=os.environ["GOOGLE_AI_STUDIO_API_KEY"])

# Embed documents (during ingestion)
result = genai.embed_content(
    model="models/text-embedding-004",
    content="Rice cultivation requires well-drained clay loam soil...",
    task_type="RETRIEVAL_DOCUMENT",
)
dense_vector = result['embedding']  # 768-dim float array

# Embed queries (during retrieval)
result = genai.embed_content(
    model="models/text-embedding-004",
    content="What fertilizer for rice in clay soil?",
    task_type="RETRIEVAL_QUERY",
)
query_vector = result['embedding']  # 768-dim float array
```

### Rate Limits & Throughput (Free Tier)

| Metric | Limit |
|--------|-------|
| **Requests per minute** | 1,500 RPM |
| **Tokens per minute** | 1,000,000 TPM |
| **Batch support** | Up to 100 texts per request |
| **Estimated ingestion speed** | ~500-1,000 chunks/minute (batched) |

### Fallback: BAAI/bge-m3 (Self-Hosted)

If API rate limits become a bottleneck during heavy batch ingestion (>10,000 documents), fall back to self-hosted **BAAI/bge-m3**:
- 1024 dimensions, 8192 token context
- Multi-function: dense + sparse + ColBERT
- ~2.2GB RAM on CPU
- No API dependency

> [!NOTE]
> Since text-embedding-004 produces dense vectors only (no sparse vectors), the Qdrant hybrid search will use **dense vector search + BM25-based sparse search** (via Qdrant's built-in sparse indexing from tokenized text) rather than a single model producing both. See Part 9 for details.

---

# PART 8 – VECTOR DATABASE

## 8.1 Comparison

| Feature | PostgreSQL + pgvector | Qdrant | Weaviate | Milvus | Chroma | LanceDB | FAISS |
|---------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Performance (1M vectors)** | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **Metadata Filtering** | ⭐⭐⭐⭐⭐ (SQL) | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ | ❌ None |
| **Hybrid Search** | ⭐⭐⭐ (via tsvector) | ⭐⭐⭐⭐⭐ (built-in) | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ❌ | ⭐⭐⭐ | ❌ |
| **Scalability** | ⭐⭐⭐ (single node) | ⭐⭐⭐⭐⭐ (distributed) | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐ | ⭐⭐ |
| **Ease of Deployment** | ⭐⭐⭐⭐⭐ (apt-get) | ⭐⭐⭐⭐⭐ (Docker) | ⭐⭐⭐ | ⭐⭐ (complex) | ⭐⭐⭐⭐⭐ (pip) | ⭐⭐⭐⭐⭐ (pip) | ⭐⭐⭐⭐⭐ (pip) |
| **Ease of Maintenance** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **Persistence** | ✅ Native | ✅ Native | ✅ Native | ✅ Native | ✅ (SQLite) | ✅ (Parquet) | ❌ In-memory |
| **Free & Open-Source** | ✅ | ✅ (Apache 2.0) | ✅ (BSD-3) | ✅ (Apache 2.0) | ✅ (Apache 2.0) | ✅ (Apache 2.0) | ✅ (MIT) |
| **Multi-vector (ColBERT)** | ❌ | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ |
| **Sparse Vector Support** | ❌ | ✅ | ✅ | ✅ | ❌ | ❌ | ❌ |
| **Production Readiness** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ |

## 8.2 Recommendation: Qdrant

### Why Qdrant?

1. **Native Hybrid Search**: Supports dense vectors + sparse vectors (BM25/SPLADE) in a single query. Dense vectors from Google AI Studio text-embedding-004 are combined with Qdrant's built-in sparse text indexing for hybrid search.

2. **Excellent Metadata Filtering**: Rich payload filtering with conditions before vector search – critical for filtering by crop, category, region.

3. **Production-Ready**: Used by hundreds of companies in production. Battle-tested.

4. **Easy Deployment**: Single Docker container or binary. No dependencies.

5. **Performance**: Written in Rust. Sub-10ms queries on 1M vectors.

6. **Free**: Apache 2.0 license. No vendor lock-in.

7. **Snapshot & Backup**: Built-in snapshot mechanism for disaster recovery.

8. **Quantization**: Built-in scalar and product quantization for memory reduction.

### Deployment

```yaml
# docker-compose.yml
services:
  qdrant:
    image: qdrant/qdrant:latest
    ports:
      - "6333:6333"  # REST API
      - "6334:6334"  # gRPC
    volumes:
      - qdrant_data:/qdrant/storage
    environment:
      QDRANT__SERVICE__GRPC_PORT: 6334
    restart: unless-stopped

volumes:
  qdrant_data:
```

### Why Not the Others?

- **pgvector**: Good but no sparse vector or ColBERT support. Would lose hybrid search capabilities.
- **Milvus**: Excellent performance but complex deployment (requires etcd, MinIO, Pulsar for distributed mode).
- **Weaviate**: Good but heavier resource usage and Java-based modules.
- **Chroma**: Great for prototyping but not battle-tested for production workloads.
- **LanceDB**: Promising but young project. Less production track record.
- **FAISS**: No metadata filtering, no persistence (requires manual management). Library, not database.

---

# PART 9 – RETRIEVAL PIPELINE

## 9.1 Complete Pipeline

```mermaid
flowchart TD
    A["🗣️ User Query<br/>'What fertilizer should I use for rice in clay soil?'"] --> B["📝 Query Preprocessing"]
    
    B --> B1["Spell Correction"]
    B1 --> B2["Query Expansion<br/>(synonyms, related terms)"]
    B2 --> B3["Language Detection"]
    B3 --> B4["Agriculture Entity Extraction<br/>(crop: rice, soil: clay)"]
    
    B4 --> C["🔢 Embedding Generation"]
    C --> C1["Google AI Studio API<br/>text-embedding-004 (768d)<br/>task_type=RETRIEVAL_QUERY"]
    
    C1 --> D["🔍 Metadata Filtering"]
    D --> D1["Filter by: category, crop, region<br/>(from extracted entities)"]
    
    D1 --> E["🔎 Hybrid Search (Qdrant)"]
    E --> E1["Dense Vector Search<br/>(cosine similarity)"]
    E --> E2["Sparse Text Search<br/>(BM25 keyword matching)"]
    E1 --> E3["Score Fusion<br/>(RRF: Reciprocal Rank Fusion)"]
    E2 --> E3
    
    E3 --> F["📋 Top-K Retrieval<br/>(K=20 candidates)"]
    
    F --> G["🏆 Reranking"]
    G --> G1["Voyage AI API<br/>voyage-rerank-2.5-lite"]
    G1 --> G2["Top-5 after reranking"]
    
    G2 --> H["📦 Context Builder"]
    H --> H1["Retrieve Parent Chunks<br/>(for selected children)"]
    H1 --> H2["Deduplicate overlapping parents"]
    H2 --> H3["Order by relevance score"]
    
    H3 --> I["📄 Prompt Construction"]
    I --> I1["System Prompt<br/>(agriculture expert persona)"]
    I1 --> I2["Retrieved Context<br/>(parent chunks with metadata)"]
    I2 --> I3["User Query"]
    I3 --> I4["Output Format Instructions<br/>(structured, with citations)"]
    
    I4 --> J["🤖 LLM Generation"]
    J --> J1["Groq API<br/>Llama 3.3 70B Versatile"]
    
    J1 --> K["📋 Answer Generation"]
    K --> K1["Structured Answer"]
    K1 --> K2["Confidence Score"]
    
    K2 --> L["📌 Citation Generation"]
    L --> L1["Map answer sentences<br/>to source chunks"]
    L1 --> L2["Format citations<br/>[Source: Document Title, Page X]"]
    
    L2 --> M["✅ Final Response to User"]
```

## 9.2 Stage Details

### Stage 1: Query Preprocessing

```python
# Pseudocode
def preprocess_query(raw_query: str) -> ProcessedQuery:
    # 1. Spell correction (SymSpell for agriculture terms)
    corrected = spell_correct(raw_query, custom_dict="agriculture_terms.txt")
    
    # 2. Language detection
    language = detect_language(corrected)  # lingua-py
    
    # 3. Entity extraction (lightweight NER or keyword matching)
    entities = extract_agriculture_entities(corrected)
    # e.g., {"crop": "rice", "soil_type": "clay", "topic": "fertilizer"}
    
    # 4. Query expansion (optional, for recall improvement)
    expanded = expand_query(corrected, entities)
    # "rice fertilizer clay soil" → "rice paddy fertilizer clay loam soil NPK"
    
    return ProcessedQuery(
        original=raw_query,
        corrected=corrected,
        language=language,
        entities=entities,
        expanded=expanded
    )
```

### Stage 2: Embedding Generation

Using Google AI Studio text-embedding-004 API:

```python
import google.generativeai as genai

genai.configure(api_key=os.environ["GOOGLE_AI_STUDIO_API_KEY"])

# Embed the query with RETRIEVAL_QUERY task type
result = genai.embed_content(
    model="models/text-embedding-004",
    content=query_text,
    task_type="RETRIEVAL_QUERY",
)
dense_vector = result['embedding']  # 768-dim float array
```

### Stage 3: Metadata Filtering

Construct Qdrant filter from extracted entities:

```python
from qdrant_client.models import Filter, FieldCondition, MatchValue

filters = Filter(must=[])
if entities.get("crop"):
    filters.must.append(
        FieldCondition(key="tags", match=MatchValue(value=entities["crop"]))
    )
if entities.get("category"):
    filters.must.append(
        FieldCondition(key="category", match=MatchValue(value=entities["category"]))
    )
```

### Stage 4: Hybrid Search

Qdrant's native hybrid search with Reciprocal Rank Fusion (RRF):

```python
from qdrant_client.models import SearchRequest, NamedVector, NamedSparseVector

results = client.query_points(
    collection_name="agriculture_kb",
    prefetch=[
        # Dense search
        Prefetch(query=dense_vector, using="dense", limit=20),
        # Sparse search
        Prefetch(query=sparse_vector, using="sparse", limit=20),
    ],
    query=FusionQuery(fusion=Fusion.RRF),  # Reciprocal Rank Fusion
    limit=20,
    query_filter=filters,
)
```

### Stage 5: Top-K Retrieval

Retrieve top 20 candidates from hybrid search. Over-retrieve (K=20) to give reranker enough candidates.

### Stage 6: Reranking (detailed in Part 10)

Cross-encoder reranking reduces 20 candidates to top 5.

### Stage 7: Context Builder

```python
def build_context(reranked_chunks: list[Chunk]) -> str:
    # Retrieve parent chunks for each child
    parent_ids = set(c.metadata["parent_chunk_id"] for c in reranked_chunks)
    parent_chunks = fetch_parent_chunks(parent_ids)
    
    # Deduplicate (multiple children may share a parent)
    unique_parents = deduplicate_by_id(parent_chunks)
    
    # Order by relevance (highest-scoring child's parent first)
    ordered_parents = sort_by_child_relevance(unique_parents, reranked_chunks)
    
    # Build context string with source attribution
    context_parts = []
    for i, parent in enumerate(ordered_parents):
        context_parts.append(
            f"[Source {i+1}: {parent.metadata['document_title']}, "
            f"Page {parent.metadata['page_number']}]\n{parent.content}"
        )
    
    return "\n\n---\n\n".join(context_parts)
```

### Stage 8: Prompt Construction

```python
SYSTEM_PROMPT = """You are Baliraja, an expert agriculture advisor for Indian farmers. 
You provide accurate, practical advice based ONLY on the provided context documents.

Rules:
1. Answer ONLY based on the provided context. If the context doesn't contain 
   the answer, say "I don't have information about this in my knowledge base."
2. Always cite your sources using [Source N] format.
3. Provide practical, actionable advice suitable for Indian farming conditions.
4. If the question involves pesticides or chemicals, always include safety precautions.
5. Respond in the same language as the question.
6. Structure your answer with clear headings and bullet points.
"""

def construct_prompt(query: str, context: str) -> str:
    return f"""{SYSTEM_PROMPT}

## Context Documents:
{context}

## Farmer's Question:
{query}

## Your Answer (with citations):"""
```

### Stage 9: Answer Generation & Citation

The LLM generates a structured answer with `[Source N]` references. Post-processing maps these back to actual document titles and page numbers.

---

# PART 10 – RERANKING

## 10.1 Reranker Comparison

| Model | Architecture | Accuracy (MTEB Rerank) | Latency (20 pairs) | Hosting | Multilingual | Free Tier |
|-------|:---:|:---:|:---:|:---:|:---:|:---:|
| **Voyage AI – voyage-rerank-2.5-lite** | Cross-Encoder (API) | 71.5 | ~200ms (cloud) | Cloud API | ✅ | ✅ (Free developer quota) |
| Cohere – rerank-v3.5 | Cross-Encoder (API) | 72.0 | ~250ms (cloud) | Cloud API | ✅ | Free trial limited |
| BAAI/bge-reranker-v2.5-gemma2-lightweight | Cross-Encoder (Local) | 73.0 | ~800ms (CPU) | Self-hosted (~2GB) | ✅ | ✅ (open-source) |
| BAAI/bge-reranker-v2-m3 | Cross-Encoder (Local) | 68.5 | ~400ms (CPU) | Self-hosted (~1.1GB) | ✅ | ✅ (open-source) |
| jinaai/jina-reranker-v2-base-multilingual | Cross-Encoder (Local) | 67.8 | ~300ms (CPU) | Self-hosted (~1.1GB) | ✅ | ✅ (open-source) |
| cross-encoder/ms-marco-MiniLM-L-12-v2 | Cross-Encoder (Local) | 58.3 | ~100ms (CPU) | Self-hosted (~130MB) | ❌ English | ✅ (open-source) |

## 10.2 Recommendation: Voyage AI – voyage-rerank-2.5-lite

### Why?

1. **High-Quality Reranking**: 71.5 on MTEB Reranking benchmark – superior to most self-hosted alternatives at this latency
2. **Free Developer Quota**: Voyage AI provides a generous free developer tier – no cost for moderate usage
3. **Multilingual**: Supports Hindi, Marathi, and other Indic languages – matches our agriculture domain needs
4. **Very Low Latency**: ~200ms to rerank 20 document pairs via API – faster than most CPU-based local models
5. **No Infrastructure Overhead**: No GPU, no RAM allocation, no model management. Pure API call.
6. **Consistent with API Architecture**: Pairs well with Google AI Studio embeddings and Groq LLM – all API-based, minimal infra

### Why Not self-hosted BGE rerankers?

Self-hosted rerankers (BGE-v2-m3, BGE-v2.5-gemma2) require 1-2GB RAM and add CPU load. Since we've moved embedding and LLM to APIs, keeping the reranker local would be the sole local model, adding unnecessary infrastructure complexity.

### Integration

```python
import voyageai

client = voyageai.Client(api_key=os.environ["VOYAGE_AI_API_KEY"])

# Rerank top-20 retrieval results
documents = [chunk.content for chunk in retrieved_chunks]
reranking = client.rerank(
    query=query_text,
    documents=documents,
    model="rerank-2.5-lite",
    top_k=5,
)

# Get reranked top-5 chunks
reranked = [(retrieved_chunks[r.index], r.relevance_score) for r in reranking.results]
```

### Rate Limits (Free Developer Tier)

| Metric | Limit |
|--------|-------|
| **Requests per minute** | 100 RPM |
| **Documents per request** | Up to 1,000 |
| **Monthly quota** | 50M tokens/month |

### Fallback: BAAI/bge-reranker-v2-m3 (Self-Hosted)

If Voyage AI rate limits are exceeded or API is unavailable, fall back to self-hosted **BAAI/bge-reranker-v2-m3**:
- ~1.1GB RAM, runs on CPU
- Multilingual cross-encoder
- No API dependency

---

# PART 11 – LLM (FREE API)

## 11.1 Model Comparison

| Model | Parameters | Context Window | MMLU Score | Agriculture Q&A | Hosting | Speed | Free Tier |
|-------|:----------:|:--------------:|:----------:|:---------------:|:-------:|:-----:|:---------:|
| **Groq – Llama 3.3 70B Versatile** | 70B | 128K | 86.0 | ⭐⭐⭐⭐⭐ | Cloud API | ~1,000 tok/s | ✅ (Free developer tier) |
| Groq – Llama 3.1 8B Instant | 8B | 128K | 69.4 | ⭐⭐⭐⭐ | Cloud API | ~1,200 tok/s | ✅ (Free developer tier) |
| Google AI Studio – Gemini 2.0 Flash | ~MoE | 1M | 83.5 | ⭐⭐⭐⭐⭐ | Cloud API | ~800 tok/s | ✅ (Free tier) |
| Qwen3-8B-Instruct (local) | 8B | 128K | 72.2 | ⭐⭐⭐⭐⭐ | Self-hosted (~5GB Q4) | ~15 tok/s | ✅ (open-source) |
| Llama-3.1-8B-Instruct (local) | 8B | 128K | 69.4 | ⭐⭐⭐⭐ | Self-hosted (~5GB Q4) | ~15 tok/s | ✅ (open-source) |
| Mistral-7B-Instruct-v0.3 (local) | 7B | 32K | 63.0 | ⭐⭐⭐ | Self-hosted (~4.5GB Q4) | ~18 tok/s | ✅ (open-source) |

## 11.2 Recommendation: Groq API – Llama 3.3 70B Versatile

### Why Llama 3.3 70B via Groq?

1. **Massive Quality Leap**: 70B parameters with 86.0 MMLU – dramatically superior reasoning compared to any 7-8B local model. Critical for nuanced agriculture advice.
2. **Extremely Fast Inference**: Groq's LPU hardware delivers ~1,000 tokens/second – 60x faster than local CPU inference. Sub-second response generation.
3. **128K Context Window**: Can handle multiple large parent chunks without truncation.
4. **Free Developer Tier**: Groq provides a generous free tier with rate limits suitable for moderate production use.
5. **Excellent RAG Response Quality**: The 70B model follows system prompts precisely, produces well-structured answers, and generates accurate citations.
6. **No Infrastructure Overhead**: No GPU, no model downloads, no quantization tuning. Pure API call.
7. **Multilingual**: Strong Hindi, Marathi, and other Indic language support from Llama 3.3 training data.

### Integration

```python
from groq import Groq

client = Groq(api_key=os.environ["GROQ_API_KEY"])

response = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion:\n{query}"},
    ],
    temperature=0.3,
    max_tokens=2048,
    top_p=0.9,
)
answer = response.choices[0].message.content
```

### Rate Limits (Free Developer Tier)

| Metric | Limit |
|--------|-------|
| **Requests per minute** | 30 RPM |
| **Requests per day** | 14,400 RPD |
| **Tokens per minute** | 6,000 TPM (input) / 6,000 TPM (output) |
| **Tokens per day** | 500,000 tokens/day |

### Fallback: Groq – Llama 3.1 8B Instant

If rate limits on the 70B model are hit, automatically fall back to **Llama 3.1 8B Instant** on Groq:
- Higher rate limits on free tier
- Still API-based, no local infra
- ~1,200 tok/s (even faster)
- 69.4 MMLU (adequate for most agriculture queries)

### Fallback: Qwen3-8B via Ollama (Self-Hosted)

If Groq API is unavailable or rate limits are consistently exceeded:
- Deploy Qwen3-8B locally via Ollama
- ~5GB RAM at Q4 quantization
- ~15 tok/s on CPU
- 72.2 MMLU – best local alternative

---

# PART 12 – ADVANCED FEATURES

## 12.1 Features Specification

| Feature | Priority | Description | Why Implement |
|---------|:--------:|-------------|---------------|
| **Hybrid Search** | P0 | Combined dense + sparse vector search | Agriculture queries mix technical terms (sparse match) with semantic intent (dense match). E.g., "NPK ratio for Kharif rice" needs both keyword and semantic matching |
| **Metadata Filtering** | P0 | Pre-filter by crop, category, region, language before vector search | Dramatically improves relevance. A rice query shouldn't return wheat documents |
| **Source Citation** | P0 | Every answer cites specific documents and page numbers | Farmers and extension workers need to verify advice sources for trust |
| **Confidence Score** | P0 | Numerical score (0-1) indicating answer reliability | Prevents acting on low-confidence answers; triggers "consult an expert" warning |
| **Multi-turn Conversation** | P1 | Maintain conversation context across messages | Farmers ask follow-up questions: "What about organic alternatives?" → needs previous context |
| **Conversation Memory** | P1 | Store and retrieve conversation history per user session | Enables follow-ups and contextual understanding |
| **Feedback Collection** | P1 | Thumbs up/down + optional comment on every answer | Provides data for ranking model improvement and knowledge gap identification |
| **Knowledge Freshness** | P1 | Track document age; prioritize recent documents; flag stale content | Agriculture advice changes: new pest varieties, updated regulations, seasonal changes |
| **Hallucination Detection** | P1 | Check if answer is grounded in retrieved context | Critical for agriculture – wrong advice can damage crops or harm farmers |
| **Guardrails** | P1 | Input/output validation to prevent harmful or off-topic responses | Prevent answering medical, political, or irrelevant questions; ensure safety warnings on pesticide advice |
| **Auto Re-indexing** | P2 | Periodically re-index documents when embedding model updates | Keeps retrieval quality consistent across model versions |
| **Access Control** | P2 | Role-based access to specific document categories | Some documents (internal SOPs, company data) should not be accessible to all users |
| **Analytics Dashboard** | P2 | Query patterns, popular topics, knowledge gaps, response times | Informs what documents to add, what topics need better coverage |
| **Audit Logs** | P2 | Log every admin action, every query, every document change | Compliance, debugging, and security |
| **Retrieval Logs** | P2 | Log retrieved chunks, reranking scores, and final context for every query | Debug retrieval quality; tune parameters |
| **Prompt Templates** | P2 | Configurable prompt templates for different query types | Disease queries need different prompts than fertilizer queries |
| **Monitoring** | P2 | System health monitoring: latency, throughput, error rates, queue depth | Operational visibility for production reliability |
| **Caching** | P2 | Cache frequent queries and their responses | Reduce LLM inference cost; improve response time for common questions |
| **Query Expansion** | P3 | Automatically expand queries with synonyms and related terms | Improves recall for farmers who may use local terminology |
| **Semantic Search** | P0 | Vector-based semantic understanding of queries | Core RAG capability – already included in retrieval pipeline |
| **Knowledge Graph** | P3 | Entity relationships: crops ↔ diseases ↔ pests ↔ chemicals ↔ regions | Enables structured reasoning: "If crop=tomato AND disease=late_blight, what chemicals are registered?" |

## 12.2 Hallucination Detection (Detail)

```mermaid
flowchart LR
    A["Generated Answer"] --> B["Sentence Splitter"]
    B --> C["For each sentence"]
    C --> D["Compute similarity<br/>with retrieved chunks"]
    D --> E{"Max similarity<br/>> 0.7?"}
    E -->|Yes| F["✅ Grounded"]
    E -->|No| G["⚠️ Potentially<br/>Hallucinated"]
    G --> H["Flag sentence<br/>Add warning"]
```

**Implementation**: After LLM generates an answer, split into sentences. Embed each sentence and compute cosine similarity against retrieved chunks. Sentences with no high-similarity match are flagged as potentially hallucinated.

## 12.3 Guardrails (Detail)

| Guardrail | Implementation |
|-----------|----------------|
| **Topic Restriction** | Classifier to detect off-topic queries (medical, political, financial) → respond with "I can only answer agriculture-related questions" |
| **Pesticide Safety** | If answer mentions any pesticide/chemical → auto-append safety warning template |
| **Dosage Validation** | If answer contains dosage numbers → cross-check against registered rates in knowledge base |
| **Harmful Content** | Output filter for advice that could cause environmental damage (e.g., banned pesticides) |
| **Input Sanitization** | Prevent prompt injection attacks by sanitizing user input |

## 12.4 Farmer Portal AI Assistant Floating Chat Widget

### Widget Behavior & Positioning
*   **FAB Placement**: A persistent, styled circular floating action button (FAB) is fixed in the bottom-right corner of every Farmer Portal page, positioned slightly a## 13.1 Architecture Diagram

```mermaid
graph TB
    subgraph "Single FastAPI Application (Port 8000)"
        APP["⚡ FastAPI Full-Stack Server<br/>(Jinja2 Templates + APIs)"]
        
        subgraph "Routing Layers"
            PORTAL["🌾 Farmer Portal Pages<br/>(/, /crop, /fertilizer, /disease)"]
            ADMIN_PAGES["⚙️ Admin Pages<br/>(/admin/*)"]
            CHAT_API["🗣️ Chat API<br/>(/api/chat)"]
            ADMIN_API["📂 Admin API<br/>(/api/v1/admin/*)"]
        end
        
        WIDGET["💬 AI Assistant Widget<br/>(Floating popup FAB)"]
    end
    
    subgraph "Authentication Layer"
        AUTH["🔐 JWT Auth<br/>(python-jose + passlib)"]
    end
    
    subgraph "Application Layer"
        ML["🤖 ML Service<br/>(ResNet9 + RandomForest)"]
        RAG["📚 RAG Service<br/>(Retrieval + Generation)"]
        KB["📁 Knowledge Base Service<br/>(Document Management)"]
    end
    
    subgraph "Processing Layer"
        WORKER["⚡ Celery Workers<br/>(Document Processing)"]
        QUEUE["📮 Redis<br/>(Task Queue + Cache)"]
    end
    
    subgraph "Document Processing Pipeline"
        VALID["✅ Validator"]
        SCAN["🛡️ ClamAV Scanner<br/>(Optional)"]
        OCR["👁️ OCR Engine<br/>(EasyOCR)"]
        PARSE["📄 Parser<br/>(PyMuPDF, python-docx)"]
        CHUNK["✂️ Chunker<br/>(Recursive + Parent-Child)"]
        EMBED["🔢 Embedding Service<br/>(Google AI Studio API)"]
    end
    
    subgraph "Retrieval Pipeline"
        RETRIEVE["🔍 Retriever<br/>(Hybrid Search)"]
        RERANK["🏆 Reranker<br/>(Voyage AI API)"]
        PROMPT["📝 Prompt Builder"]
        LLM["🧠 LLM<br/>(Groq API – Llama 3.3 70B)"]
    end
    
    subgraph "Storage Layer"
        VDB["💎 Qdrant<br/>(Vector Database)"]
        PG["🐘 PostgreSQL<br/>(Metadata + Auth)"]
        STORE["📦 File Storage<br/>(Local / S3-compatible)"]
    end
    
    subgraph "Monitoring"
        MON["📊 Prometheus + Grafana"]
        LOG["📋 Structured Logging<br/>(JSON logs)"]
    end
    
    PORTAL -.->|Embeds HTML| WIDGET
    WIDGET -.->|AJAX POST| CHAT_API
    
    APP --> PORTAL
    APP --> ADMIN_PAGES
    APP --> CHAT_API
    APP --> ADMIN_API
    
    CHAT_API --> AUTH
    ADMIN_API --> AUTH
    AUTH --> ML
    AUTH --> RAG
    AUTH --> KB
    
    KB --> WORKER
    WORKER --> QUEUE
    QUEUE --> WORKER
    
    WORKER --> VALID
    VALID --> SCAN
    SCAN --> OCR
    OCR --> PARSE
    PARSE --> CHUNK
    CHUNK --> EMBED
    EMBED --> VDB
    
    RAG --> RETRIEVE
    RETRIEVE --> VDB
    RETRIEVE --> RERANK
    RERANK --> PROMPT
    PROMPT --> LLM
    
    ML --> PG
    KB --> PG
    KB --> STORE
    
    APP --> MON
    WORKER --> LOG
```

## 13.2 Component Responsibilities

| Component | Responsibility |
|-----------|----------------|
| **Farmer Portal** | Jinja2 templates (index, crop, fertilizer, disease pages) served directly by FastAPI. Standard portal forms and ML predictions are augmented by the RAG Chat widget. |
| **AI Assistant Widget** | A floating popup FAB injected on all Farmer Portal pages that opens an expandable split-screen right-side chat panel for natural language Q&A. |
| **Admin Panel** | Served by FastAPI; used strictly for administrative login, document uploads, collection management, re-indexing tasks, logs, and global RAG settings. (NOT the user-facing chat). |
| **FastAPI App** | A single full-stack ASGI framework handling HTTP routing, HTML templates, REST APIs, JSON validation, rate limiting, and session state. |
| **JWT Auth** | Token-based authorization protecting administrative endpoints (`/admin/*` and `/api/v1/admin/*`). |
| **ML Service** | Coordinates RandomForest and ResNet9 models; handles tabular predictions and plant disease vision checks. |
| **RAG Service** | Orchestrates query flow: preprocessing → embedding request → vector search → reranking → Groq LLM API invocation → response building. |
| **Knowledge Base Service** | Document metadata CRUD, versions control, file archiving, and re-indexing signals. |
| **Celery Workers** | Offloads resource-heavy document processing: OCR, parsing, recursive chunking, and embedding API tasks. |
| **Redis** | Message broker for Celery; caching query responses (TTL: 1 hour); session state. |
| **Validator** | Validates uploaded document dimensions, extensions, magic signatures, and integrity. |
| **ClamAV Scanner (Optional)** | Optional production security tool; quarantines files containing potential malware signatures before ingestion. |
| **OCR Engine** | Converts scanned images and non-extractable PDFs to text (EasyOCR with Indic language model). |
| **Parser** | Extracts text and tables from standard document formats (PyMuPDF, openpyxl, python-docx). |
| **Chunker** | Breaks text into parent-child formats ensuring structured chunk borders. |
| **Embedding Service** | Outsources embedding calculations to Google AI Studio text-embedding-004 API. |
| **Retriever** | Performs hybrid queries in Qdrant DB (dense search + BM25 keyword matching) using metadata filters. |
| **Reranker** | Dispatches top-20 chunks to Voyage AI API for high-confidence rerank (top-5). |
| **Prompt Builder** | Merges system instructions, user query, and historical chat context with retrieved parent text. |
| **LLM** | Communicates with Groq API (Llama 3.3 70B Versatile) for streaming, citation-linked answers. |
| **Qdrant** | High-performance vector database storing document chunks and sparse/dense indices. |
| **PostgreSQL** | Stores administrative credentials, file records, task queues metadata, audit trails, and feedback metrics. |
| **File Storage** | Standard file system (or S3 bucket) storing raw uploaded binaries and PDFs. |
| **Prometheus + Grafana** | Gathers system telemetry, CPU usage, API latency, and queue depths. |
| **Structured Logging** | Centralized python-structlog file emitting serialized JSON records for auditing. |

## 13.3 Data Flow – Complete RAG Query

```mermaid
sequenceDiagram
    participant U as User
    participant FAB as Floating FAB / Widget
    participant FE as Farmer Portal (Jinja2)
    participant API as FastAPI App (/api/chat)
    participant RAG as RAG Service
    participant EMB as Google AI Studio
    participant VDB as Qdrant
    participant RR as Voyage AI
    participant PB as Prompt Builder
    participant LLM as Groq API
    participant PG as PostgreSQL
    participant CACHE as Redis

    U->>FAB: Click circular assistant button
    FAB->>FE: Slide out right-side chat panel (split screen)
    U->>FE: Type query and click send: "What fertilizer for rice in clay soil?"
    FE->>API: POST /api/chat {query: "..."}
    
    API->>CACHE: Check query cache
    CACHE-->>API: Cache MISS
    
    API->>RAG: process_query(query)
    RAG->>RAG: Preprocess (spell check, entity extraction)
    Note over RAG: entities: {crop: rice, soil: clay, topic: fertilizer}
    
    RAG->>EMB: Encode query (text-embedding-004, RETRIEVAL_QUERY)
    EMB-->>RAG: dense_vec(768d)
    
    RAG->>VDB: Hybrid search with filters
    Note over VDB: Filter: tags contains "rice"<br/>Dense search + BM25 sparse search<br/>RRF fusion → Top 20
    VDB-->>RAG: 20 candidate chunks
    
    RAG->>RR: Rerank(query, 20 chunks) via voyage-rerank-2.5-lite
    RR-->>RAG: Top 5 scored chunks
    
    RAG->>VDB: Fetch parent chunks for top 5
    VDB-->>RAG: Parent chunks (full context)
    
    RAG->>PB: Build prompt(system, context, query)
    PB-->>RAG: Formatted prompt
    
    RAG->>LLM: Generate answer (Llama 3.3 70B via Groq)
    LLM-->>RAG: Answer with [Source N] citations
    
    RAG->>RAG: Post-process (citation mapping, confidence score)
    RAG-->>API: Response object
    
    API->>CACHE: Store in cache (TTL: 1 hour)
    API->>PG: Log query + response
    API-->>FE: JSON response
    FE-->>U: Render formatted answer with citations inside right-side panel
```

# PART 14 – TECHNOLOGY STACK

## 14.1 Complete Stack

| Layer | Technology | Version | License | Why Selected |
|-------|-----------|---------|---------|--------------|
| **Application Framework** | FastAPI (full-stack) | 0.115+ | MIT | Single framework for serving Farmer Portal templates, Admin templates, and REST/WebSocket APIs; eliminates dual-framework overhead. |
| **Authentication** | python-jose + passlib | Latest | MIT | Lightweight JWT implementation; bcrypt password hashing |
| **OCR** | EasyOCR | 1.7+ | Apache 2.0 | Best free OCR for Hindi + English; GPU optional |
| **Document Parsing** | PyMuPDF + python-docx + openpyxl | Latest | Various OSS | Best-in-class parsers for each format; all open-source |
| **Embedding Model** | Google AI Studio – text-embedding-004 | Latest | Free API (Google ToS) | High-quality multilingual embeddings; free API; no local hosting |
| **Vector Database** | Qdrant | 1.12+ | Apache 2.0 | Native hybrid search, sparse vectors, excellent filtering, Rust performance |
| **Reranker** | Voyage AI – voyage-rerank-2.5-lite | Latest | Free API (Voyage ToS) | High-quality reranking; free developer quota; low latency; no local hosting |
| **LLM** | Groq – Llama 3.3 70B Versatile | Latest | Free API (Groq ToS) | 70B quality via free API; ~1000 tok/s; 128K context; multilingual |
| **Task Queue** | Celery + Redis | 5.4+ | BSD | Industry standard async task processing; reliable; well-documented |
| **Caching** | Redis | 7+ | RSALv2/SSPL → Valkey (BSD) | In-memory cache; also serves as Celery broker; query result caching |
| **Monitoring** | Prometheus + Grafana | Latest | Apache 2.0 | Industry standard metrics + visualization; free |
| **Logging** | Python `structlog` + JSON | Latest | MIT | Structured JSON logs; easy to parse and search |
| **Deployment** | Docker + Docker Compose | Latest | Apache 2.0 | Container isolation; reproducible deployments; easy scaling |
| **Kubernetes** | K8s (optional, Phase 4) | Latest | Apache 2.0 | Horizontal scaling; auto-healing; rolling updates |
| **Virus Scan (Optional)** | ClamAV (Optional) | Latest | GPL v2 | Optional production security tool; not required for local/MVP development. |
| **File Storage** | Local filesystem → MinIO (S3-compatible) | Latest | AGPL v3 | MinIO for production; local for development |

## 14.2 Why Each Technology

### FastAPI full-stack application using Jinja2 templates

> [!NOTE]
> The project utilizes a single FastAPI full-stack application to serve the Farmer Portal, the Admin Panel, and the backend REST APIs. This removes the dual Flask + FastAPI overhead, simplifying deployment, authentication, and communication.

- **Unified Routing**: Serves all HTML pages (Jinja2) and JSON REST APIs from a single server.
- **Async Execution**: Dynamic operations like model predictions and WebSocket progress tracking execute asynchronously.
- **Pydantic Validation**: Robust type hints and data validation for API endpoints.
- **WebSocket Support**: Enables real-time progress updates during document ingestion.

### PostgreSQL over SQLite

- The current project has no database. PostgreSQL is chosen for:
  - JSONB columns for flexible chunk metadata
  - Full-text search for document management
  - Robust transaction support
  - Production-grade reliability
  - pgvector extension available as fallback if Qdrant is unavailable

### Celery over simple threading

- Document processing is CPU-intensive (OCR, embedding)
- Celery provides: task retry, progress tracking, priority queues, distributed processing
- Redis as broker is already needed for caching

### Docker Compose for deployment

- All services (FastAPI, PostgreSQL, Qdrant, Redis, ClamAV) managed as single stack
- External APIs (Google AI Studio, Voyage AI, Groq) configured via environment variables
- Reproducible across development, staging, and production
- Easy scaling (replicate workers)

---

# PART 15 – IMPLEMENTATION ROADMAP

## Development Environment

The project is designed to work with a compatible range of Python versions instead of a single fixed version to improve maintainability and future compatibility. The project has been tested on Python 3.12, but any compatible Python version between 3.11 and 3.13 is supported (Python >= 3.11 and < 3.14).

> [!NOTE]
> ClamAV is optional and not required for MVP/local development. It can be added later in production if document upload security scanning is required.

### Implementation Tasks
- Install a compatible Python version (>=3.11,<3.14)
- Create a dedicated Python virtual environment (venv)
- Activate the virtual environment
- Install dependencies using requirements.txt
- Configure environment variables
- Verify FastAPI starts successfully
- Add venv/, __pycache__/, .env and temporary files to .gitignore
- Never commit the virtual environment to GitHub
- Commit only source code, requirements.txt, .env.example and documentation

### Local Setup Instructions
1. Install a compatible Python version (>=3.11,<3.14)
2. Clone the repository
3. Create virtual environment:
   ```bash
   python3 -m venv venv
   ```
4. Activate virtual environment:
   - On macOS/Linux:
     ```bash
     source venv/bin/activate
     ```
   - On Windows:
     ```cmd
     venv\Scripts\activate
     ```
5. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
6. Configure `.env` from `.env.example`
7. Run FastAPI application:
   ```bash
   uvicorn app.main:app --reload
   ```

---

## Phase 1 – MVP (Weeks 1-4)

### Objectives
- Basic RAG pipeline working end-to-end served via unified FastAPI application
- Admin can upload PDF documents and manage settings
- Users can ask agriculture questions from the chat widget and get answers with citations

### Features
- [ ] Serves core pages (/, /crop, /fertilizer, /disease) via FastAPI full-stack application (Jinja2)
- [ ] Document upload (PDF only)
- [ ] Basic text extraction (PyMuPDF)
- [ ] Fixed-size chunking (512 tokens)
- [ ] Google AI Studio API embedding generation (text-embedding-004)
- [ ] Qdrant vector storage and dense vector search
- [ ] `/api/chat` API endpoint for chat panel questions
- [ ] Expandable right-side chat panel inside Farmer Portal (split screen)
- [ ] AI Assistant floating chat widget (FAB) loaded on home page
- [ ] Groq API answer generation (Llama 3.3 70B Versatile)
- [ ] Simple Admin upload page (under `/admin/upload`)
- [ ] API key management via environment variables (Google AI Studio, Groq)

### APIs
- `POST /api/v1/admin/documents/upload`
- `GET /api/v1/admin/documents`
- `POST /api/chat`

### Database Changes
- Create `documents`, `chunks`, `processing_jobs` tables in PostgreSQL

### Deliverables
- Working `/api/chat` endpoint and RAG processor
- Document upload and vector indexing pipeline
- Farmer Portal with expandable right-side chat widget on index page
- Admin page for PDF uploads and logging
- Docker Compose setup for backend infrastructure (PostgreSQL, Qdrant, Redis, optional ClamAV)

### Risks
- API rate limits may throttle during peak usage → mitigate with request queuing and caching
- API availability depends on external services → mitigate with retry logic and local fallback

### Complexity: **Medium**

### Success Criteria
- Upload a PDF → click assistant FAB → ask question → get correct answer with citations inside the right panel
- End-to-end latency < 3 seconds on normal queries

---

## Phase 2 – Production (Weeks 5-8)

### Objectives
- Multi-format document support (DOCX, XLSX, etc.)
- Hybrid search with Voyage AI reranking
- Complete Admin Panel with CRUD, queue monitor, logs, and settings
- AI Assistant widget available on every portal page with full collapse/close behavior

### Features
- [ ] Support all document formats (DOCX, PPTX, XLSX, CSV, TXT, MD)
- [ ] OCR for scanned PDFs and images (EasyOCR)
- [ ] Recursive chunking with parent-child relationship
- [ ] Hybrid search (dense via Google AI Studio + BM25 sparse via Qdrant)
- [ ] Voyage AI reranking API integration (voyage-rerank-2.5-lite)
- [ ] AI Assistant widget FAB loaded on all Farmer Portal pages with text callout bubble
- [ ] Right-side chat panel close/minimize toggle and session persistence
- [ ] Highlighted citation rendering in chat panel pointing to document name and page number
- [ ] Admin login (`/admin/login`), dashboard (`/admin/dashboard`), document management grid (`/admin/documents`), logs (`/admin/logs`), settings (`/admin/settings`)
- [ ] Ensure administrative document uploads immediately index and sync to the chat retrieval database
- [ ] JWT authentication for all Admin Panel routes
- [ ] MIME validation, file signature validation, and optional ClamAV scanning
- [ ] Duplicate detection (SHA-256 and SimHash check)
- [ ] RAG integration for standard results pages (replace disease_dic, fertilizer_dic, and crop details)

### APIs
All Phase 1 APIs plus:
- Full document CRUD APIs
- Processing queue APIs
- System health API
- Authentication APIs (login, refresh, logout)
- Feedback API

### Database Changes
- Add `admin_users`, `query_logs`, `feedback`, `document_versions`, `system_settings` tables
- Add indexes on `documents.category`, `documents.processing_status`

### Deliverables
- Production-ready admin panel
- Multi-format document processing pipeline
- Hybrid search with reranking
- Integrated RAG responses in existing disease/fertilizer/crop modules
- Authentication system

### Risks
- OCR quality for Hindi documents → mitigate with EasyOCR Hindi model
- Admin panel complexity → mitigate with iterative development

### Complexity: **High**

### Success Criteria
- Upload 100 documents of various formats → all processed successfully
- Hybrid search improves retrieval quality by >20% over dense-only
- Admin can manage full document lifecycle
- Disease/fertilizer pages show RAG-augmented responses

---

## Phase 3 – Optimization (Weeks 9-12)

### Objectives
- Performance optimization
- Advanced features
- Quality improvements

### Features
- [ ] Query caching (Redis)
- [ ] Conversation memory (multi-turn)
- [ ] Hallucination detection
- [ ] Guardrails (topic restriction, safety warnings)
- [ ] Confidence scoring
- [ ] Knowledge freshness tracking
- [ ] Analytics dashboard
- [ ] Audit logging
- [ ] Metadata filtering in search UI
- [ ] Query expansion
- [ ] Prompt templates (per query type)
- [ ] Monitoring (Prometheus + Grafana)
- [ ] Performance tuning (Qdrant quantization, embedding batching)

### APIs
- Analytics APIs
- Settings APIs
- Audit log APIs

### Database Changes
- Add analytics materialized views
- Add audit_logs table
- Add conversation_sessions table

### Deliverables
- Sub-5-second response time on CPU
- Analytics dashboard with query patterns
- Hallucination detection on every response
- Guardrails preventing off-topic and harmful outputs
- Monitoring dashboards

### Risks
- Hallucination detection may have false positives → tune threshold iteratively
- Caching may serve stale answers → implement cache invalidation on document updates

### Complexity: **High**

### Success Criteria
- 90%+ of answers are grounded in retrieved context (hallucination rate < 10%)
- P95 response time < 8 seconds
- Cache hit rate > 30% for repeated queries
- Analytics dashboard showing top-10 query topics

---

## Phase 4 – Enterprise (Weeks 13-20)

### Objectives
- Enterprise-grade reliability
- Multi-tenancy
- Advanced AI features
- Kubernetes deployment

### Features
- [ ] Multi-tenancy (organization-based isolation)
- [ ] Role-based access control (RBAC) for document categories
- [ ] Knowledge graph integration (Neo4j optional)
- [ ] Fine-tuned embedding model on agriculture corpus
- [ ] A/B testing for retrieval strategies
- [ ] Auto re-indexing on model updates
- [ ] Backup and disaster recovery
- [ ] Kubernetes deployment manifests
- [ ] Horizontal scaling (multiple workers, replicated services)
- [ ] Multi-language query support (Hindi, Marathi)
- [ ] Mobile-responsive chat interface
- [ ] API rate limiting and throttling
- [ ] Document access control (per-user or per-role)
- [ ] Batch query API for programmatic access
- [ ] Webhook notifications for processing events

### APIs
- Multi-tenancy APIs
- RBAC APIs
- Batch query API
- Webhook configuration APIs

### Database Changes
- Add `organizations`, `user_organizations`, `document_access_rules` tables
- Tenant isolation at database level

### Deliverables
- Kubernetes deployment with auto-scaling
- Multi-tenant knowledge base isolation
- Fine-tuned agriculture embedding model
- Disaster recovery procedures and tested backups
- Multi-language support for Hindi and Marathi

### Risks
- Multi-tenancy adds significant complexity → mitigate with clear data isolation patterns
- Fine-tuning requires labeled agriculture data → mitigate by starting with curated dataset

### Complexity: **Very High**

### Success Criteria
- Support 3+ independent organizations on same infrastructure
- Zero data leakage between tenants
- System recoverable from backup within 1 hour
- Kubernetes handling 100+ concurrent queries

---

# PART 16 – DELIVERABLES

## 16.1 Architecture Diagrams

### System Architecture (see Part 13.1)

All major architecture diagrams are embedded inline throughout this document using Mermaid:
- **Part 1.1**: Project Architecture (current state)
- **Part 3.2**: Document Ingestion Pipeline
- **Part 9.1**: Complete Retrieval Pipeline
- **Part 13.1**: Complete System Architecture
- **Part 13.3**: RAG Query Sequence Diagram

### Deployment Architecture

```mermaid
graph TB
    subgraph "Docker Compose Stack"
        subgraph "Application Containers"
            NGINX["🔀 Nginx<br/>(Reverse Proxy)"]
            FASTAPI_APP["⚡ FastAPI Full-Stack App<br/>(Port 8000)"]
            CELERY["⚙️ Celery Worker x2"]
        end
        
        subgraph "Storage Containers"
            PG["🐘 PostgreSQL<br/>(Port 5432)"]
            QDRANT["💎 Qdrant<br/>(Port 6333)"]
            REDIS["🔴 Redis<br/>(Port 6379)"]
        end
        
        subgraph "Infrastructure Containers"
            CLAMAV["🛡️ ClamAV<br/>(Optional, Port 3310)"]
            PROM["📊 Prometheus<br/>(Port 9090)"]
            GRAFANA["📈 Grafana<br/>(Port 3000)"]
        end
    end
    
    subgraph "External APIs (No containers needed)"
        GOOGLE["🔢 Google AI Studio<br/>(text-embedding-004)"]
        VOYAGE["🏆 Voyage AI<br/>(voyage-rerank-2.5-lite)"]
        GROQ["🧠 Groq<br/>(Llama 3.3 70B)"]
    end
    
    subgraph "Volumes"
        V1["pg_data"]
        V2["qdrant_data"]
        V3["redis_data"]
        V4["file_storage"]
    end
    
    NGINX --> FASTAPI_APP
    FASTAPI_APP --> PG
    FASTAPI_APP --> QDRANT
    FASTAPI_APP --> REDIS
    FASTAPI_APP -.->|API calls| GOOGLE
    FASTAPI_APP -.->|API calls| VOYAGE
    FASTAPI_APP -.->|API calls| GROQ
    CELERY --> REDIS
    CELERY --> PG
    CELERY --> QDRANT
    CELERY -.->|API calls| GOOGLE
    CELERY -.->|Optional| CLAMAV
    
    PG --> V1
    QDRANT --> V2
    REDIS --> V3
    FASTAPI_APP --> V4
```

## 16.2 Proposed Folder Structure

```
project/
│
├── app/                              # Core FastAPI Python source code (main.py, config.py, core/, api/, db/, pipeline/, workers/)
├── templates/                        # Jinja2 HTML templates (portal/ and admin/ pages)
├── static/                           # Static assets (css/ and js/ chat actions)
├── uploads/                          # Temporary or local document uploads directory
├── docs/                             # Architecture and API documentation files
├── tests/                            # PyTest unit and integration tests
├── venv/                             # Python virtual environment (ignored in git)
├── requirements.txt                  # Python dependencies
├── .env.example                      # Environment variables template
├── .gitignore                        # Git exclusion rules
└── README.md                         # Setup and execution guide
```

> [!NOTE]
> The venv directory is created only for local development and must never be committed to GitHub.

## 16.3 Docker Compose (Production)

```yaml
# docker-compose.yml
version: "3.9"

services:
  # Reverse Proxy
  nginx:
    image: nginx:alpine
    ports:
      - "80:80"
    volumes:
      - ./docker/nginx.conf:/etc/nginx/nginx.conf
    depends_on:
      - fastapi-app

  # Unified FastAPI App (Farmer Portal + Admin Panel + REST APIs)
  fastapi-app:
    build:
      context: .
      dockerfile: docker/Dockerfile.fastapi
    environment:
      - DATABASE_URL=postgresql://baliraja:secret@postgres:5432/baliraja
      - QDRANT_URL=http://qdrant:6333
      - REDIS_URL=redis://redis:6379
      # API Keys for external AI services
      - GOOGLE_AI_STUDIO_API_KEY=${GOOGLE_AI_STUDIO_API_KEY}
      - VOYAGE_AI_API_KEY=${VOYAGE_AI_API_KEY}
      - GROQ_API_KEY=${GROQ_API_KEY}
    depends_on:
      - postgres
      - qdrant
      - redis

  # Celery Worker
  celery-worker:
    build:
      context: .
      dockerfile: docker/Dockerfile.worker
    environment:
      - DATABASE_URL=postgresql://baliraja:secret@postgres:5432/baliraja
      - QDRANT_URL=http://qdrant:6333
      - REDIS_URL=redis://redis:6379
      - ENABLE_CLAMAV=false
      # Embedding API for document ingestion
      - GOOGLE_AI_STUDIO_API_KEY=${GOOGLE_AI_STUDIO_API_KEY}
    depends_on:
      - redis
      - postgres
      - qdrant
    deploy:
      replicas: 2

  # PostgreSQL
  postgres:
    image: postgres:16-alpine
    environment:
      - POSTGRES_DB=baliraja
      - POSTGRES_USER=baliraja
      - POSTGRES_PASSWORD=secret
    volumes:
      - pg_data:/var/lib/postgresql/data

  # Qdrant Vector Database
  qdrant:
    image: qdrant/qdrant:latest
    volumes:
      - qdrant_data:/qdrant/storage

  # Redis
  redis:
    image: redis:7-alpine
    volumes:
      - redis_data:/data

  # ClamAV (Optional production service; disabled for local development)
  # clamav:
  #   image: clamav/clamav:stable
  #   volumes:
  #     - clamav_data:/var/lib/clamav

  # Prometheus
  prometheus:
    image: prom/prometheus:latest
    volumes:
      - ./docker/prometheus.yml:/etc/prometheus/prometheus.yml

  # Grafana
  grafana:
    image: grafana/grafana:latest
    ports:
      - "3000:3000"

volumes:
  pg_data:
  qdrant_data:
  redis_data:
  # clamav_data:
```

> [!NOTE]
> **No Ollama or embedding service containers are needed.** All AI inference (embedding, reranking, LLM) is handled by external APIs (Google AI Studio, Voyage AI, Groq). This significantly reduces Docker stack complexity and RAM requirements.

## 16.4 Security Recommendations

| Area | Recommendation |
|------|----------------|
| **API Security** | JWT tokens with short expiry; HTTPS everywhere; CORS whitelist |
| **File Upload** | Virus scanning; MIME validation; file size limits; extension whitelist |
| **Database** | Parameterized queries (SQLAlchemy ORM); encrypted connections; regular backups |
| **Authentication** | bcrypt password hashing; rate-limited login; account lockout after 5 failures |
| **Secrets** | Environment variables; never hardcode (current `config.py` has hardcoded API key ⚠️) |
| **PII** | Optional PII detection before indexing; redaction capability |
| **Prompt Injection** | Input sanitization; output validation; system prompt isolation |
| **Network** | Internal Docker network for service-to-service; only Nginx exposed externally |

> [!WARNING]
> The current project has a **hardcoded API key** in [config.py](file:///Users/apple/Desktop/Bliraja%20Rag%20/baliraja-Agriculture-Portal/app/config.py): `weather_api_key = "9d7cde1f6d07ec55650544be1631307e"`. This must be moved to environment variables immediately.

## 16.5 Scalability Recommendations

| Bottleneck | Solution |
|-----------|----------|
| **Embedding Generation** | Batch API requests (100 texts/request); async workers; request queuing |
| **LLM Inference** | Response caching; Groq API handles scaling automatically; fallback to 8B model for burst traffic |
| **Vector Search** | Qdrant sharding for >10M vectors; quantization for memory reduction |
| **Document Processing** | Scale Celery workers horizontally; Redis cluster for queue |
| **Database** | Connection pooling; read replicas for analytics; proper indexing |
| **Concurrent Users** | Nginx load balancing; FastAPI async; connection pooling |
| **API Rate Limits** | Request queuing with backpressure; response caching to reduce API calls; automatic fallback to lower-tier models |

## 16.6 Performance Optimization

| Metric | Target | Optimization |
|--------|--------|-------------|
| **Query Latency (P50)** | < 3s | Caching, ONNX embeddings, Qdrant HNSW tuning |
| **Query Latency (P95)** | < 8s | LLM quantization, pre-computed embeddings, connection pooling |
| **Document Processing** | < 60s per PDF | Async processing, batched embedding, parallel parsing |
| **Search Accuracy** | > 85% relevant in top-5 | Hybrid search, reranking, metadata filtering |
| **Cache Hit Rate** | > 30% | Redis caching with smart invalidation |
| **Uptime** | > 99.5% | Docker restart policies, health checks, monitoring alerts |

## 16.7 Cost Optimization

| Decision | Cost Impact |
|----------|------------|
| **Groq API (Llama 3.3 70B) – Free tier** | $0/month for moderate usage (~500 queries/day) vs $500+/month for OpenAI API |
| **Google AI Studio API (text-embedding-004) – Free tier** | $0/month (1,500 RPM) vs $200+/month for OpenAI Embeddings |
| **Voyage AI API (voyage-rerank-2.5-lite) – Free tier** | $0/month (developer quota) vs $100+/month for Cohere Rerank |
| **Qdrant self-hosted** | $0/month vs $100+/month for managed service |
| **ClamAV** | $0/month vs $50+/month for commercial antivirus |
| **Docker Compose** | $0 orchestration vs $100+/month for managed K8s |
| **No GPU / No local models** | Eliminates need for GPU VPS ($100-300/month savings) |
| **Total Infrastructure** | ~$10-25/month (VPS with 4-8GB RAM sufficient – no local models) |

## 16.8 Backup Strategy

| Component | Strategy | Frequency | Retention |
|-----------|----------|-----------|-----------|
| **PostgreSQL** | `pg_dump` to compressed SQL file | Daily | 30 days |
| **Qdrant** | Qdrant snapshots API | Daily | 14 days |
| **File Storage** | rsync to backup volume/S3 | Daily | 90 days |
| **Redis** | RDB snapshots | Hourly | 7 days |
| **API Keys & Config** | Git repository + encrypted secrets | On every change | Full history |

## 16.9 Disaster Recovery

| Scenario | Recovery Time Objective | Recovery Point Objective | Procedure |
|----------|:-----------------------:|:----------------------:|-----------|
| **Single Container Crash** | < 30 seconds | 0 (no data loss) | Docker restart policy: `unless-stopped` |
| **Host Server Failure** | < 1 hour | Last daily backup | Restore from backups on new server |
| **Database Corruption** | < 2 hours | Last daily backup | Restore PostgreSQL from `pg_dump` |
| **Vector DB Corruption** | < 2 hours | Last daily backup | Restore Qdrant from snapshot; re-index if needed |
| **Complete Data Loss** | < 4 hours | Last daily backup | Full restore from offsite backups |

## 16.10 Monitoring Strategy

```mermaid
graph LR
    subgraph "Metrics Collection"
        APP["FastAPI<br/>prometheus_client"] --> PROM["Prometheus"]
        CELERY_M["Celery<br/>flower_metrics"] --> PROM
        PG_EXP["postgres_exporter"] --> PROM
        QDRANT_M["Qdrant /metrics"] --> PROM
        REDIS_EXP["redis_exporter"] --> PROM
    end
    
    subgraph "Visualization"
        PROM --> GRAFANA["Grafana Dashboards"]
    end
    
    subgraph "Alerting"
        PROM --> ALERT["AlertManager"]
        ALERT --> EMAIL["Email"]
        ALERT --> SLACK["Slack/Webhook"]
    end
    
    subgraph "Key Metrics"
        M1["Query latency (P50, P95, P99)"]
        M2["Document processing time"]
        M3["Queue depth"]
        M4["Error rate"]
        M5["Cache hit rate"]
        M6["LLM tokens/second"]
        M7["Vector DB query time"]
    end
```

### Key Alerts

| Alert | Condition | Severity |
|-------|-----------|----------|
| High Query Latency | P95 > 15s for 5 minutes | Warning |
| Processing Queue Backlog | Queue depth > 50 for 10 minutes | Warning |
| LLM Service Down | Health check fails for 30 seconds | Critical |
| Qdrant Down | Health check fails for 30 seconds | Critical |
| Disk Usage High | > 85% on any volume | Warning |
| Error Rate Spike | > 5% error rate for 5 minutes | Critical |

---

## 16.11 Decision Matrix Summary

| Decision | Options Considered | Selected | Key Reason |
|----------|-------------------|----------|------------|
| **Embedding Model** | Google AI Studio text-embedding-004, BGE-M3, Nomic, Jina, E5, OpenAI, Cohere | **Google AI Studio – text-embedding-004** | Free API + multilingual + no local hosting + high quality |
| **Vector Database** | pgvector, Qdrant, Weaviate, Milvus, Chroma, LanceDB, FAISS | **Qdrant** | Native hybrid search + sparse vectors + production-ready |
| **LLM** | Groq Llama 3.3 70B, Groq Llama 3.1 8B, Gemini Flash, Qwen3-8B (local), Mistral-7B (local) | **Groq – Llama 3.3 70B Versatile** | 70B quality via free API + ~1000 tok/s + 128K context |
| **Reranker** | Voyage AI rerank-2.5-lite, Cohere rerank-v3.5, BGE-v2-m3 (local), BGE-v2.5-gemma2 (local) | **Voyage AI – voyage-rerank-2.5-lite** | Free developer quota + low latency + no local hosting |
| **Chunking** | Fixed, Recursive, Semantic, Parent-Child, Agentic | **Recursive + Parent-Child** | Best balance of quality + performance for agriculture docs |
| **Task Queue** | Celery+Redis, RQ, Dramatiq | **Celery+Redis** | Industry standard + reliable + well-documented |
| **Application Framework** | Flask, FastAPI, Django | **FastAPI (full-stack)** | Serves Jinja2 portal/admin templates and RAG REST APIs from a single server; eliminates dual-framework overhead |
| **OCR** | EasyOCR, Tesseract, Surya | **EasyOCR** | Hindi+English support + good accuracy + GPU optional |

---

## Open Questions

> [!IMPORTANT]
> **1. Hardware Availability**: The API-based stack (Google AI Studio + Voyage AI + Groq) dramatically reduces hardware requirements. A VPS with **4-8GB RAM** is sufficient (PostgreSQL + Qdrant + Redis + ClamAV only). Please confirm your available hardware.

> [!IMPORTANT]
> **2. Language Priority**: Which languages should be supported initially? The document recommends Hindi + English + Marathi, but this affects OCR configuration. (Embedding and LLM already support all Indic languages via their APIs.)

> [!IMPORTANT]
> **3. Migration Effort**: Since we are migrating the existing Flask application entirely to FastAPI (single codebase), we will adapt the existing Jinja2 templates (index, crop, fertilizer, disease) and prediction logic into FastAPI endpoints. Are there any custom Flask modules or extensions (e.g., Flask-Bootstrap) in use that we need to look out for?

> [!IMPORTANT]
> **4. API Key Provisioning**: Have you created free accounts on [Google AI Studio](https://aistudio.google.com/), [Voyage AI](https://www.voyageai.com/), and [Groq](https://console.groq.com/)? All three offer free developer tiers sufficient for this project.

> [!IMPORTANT]
> **5. Deployment Target**: Where will this be deployed? (Local server, cloud VM, managed Kubernetes, Heroku, etc.) This affects the infrastructure choices in Phase 4.
