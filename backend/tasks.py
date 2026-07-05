import os
import backend.config as config
from backend.rag.parser import parse_pdf, chunk_text
from backend.rag.llm_provider import get_embedding
from backend.rag.client import ensure_collection, upsert

def process_pdf_background(file_path: str, filename: str):
    """
    Parse, chunk, embed and index PDF documents in the background.
    """
    try:
        pages = parse_pdf(file_path)
        
        # Ensure collection exists in Qdrant
        ensure_collection(collection_name="baliraja_kb", vector_size=768)
        
        points = []
        count = 0
        for page in pages:
            page_num = page["page_num"]
            text = page["text"]
            
            # Chunk the extracted page text
            chunks = chunk_text(text, chunk_size=500)
            
            for idx, chunk in enumerate(chunks):
                try:
                    # Generate embedding vector
                    vector = get_embedding(chunk, is_query=False)
                    
                    # Compute unique 64-bit integer ID for the point
                    point_id = hash(f"{filename}_{page_num}_{idx}") & 0xFFFFFFFFFFFFFFFF
                    
                    points.append({
                        "id": point_id,
                        "vector": vector,
                        "payload": {
                            "text": chunk,
                            "document_name": filename,
                            "page_number": page_num
                        }
                    })
                    count += 1
                except Exception as embed_err:
                    print(f"Embedding chunk failed in background task: {embed_err}")
        
        if points:
            upsert(points=points, collection_name="baliraja_kb")
            print(f"Successfully indexed {count} chunks for document: {filename}")
    except Exception as e:
        print(f"Failed to process PDF {filename} in background: {e}")
