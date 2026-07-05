from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

# Schemas
from backend.api.schemas import ChatMessageRequest

# RAG Helpers
import backend.config as config
from backend.rag.llm_provider import get_embedding, generate_completion
from backend.rag.client import search

router = APIRouter()

@router.post("/api/chat")
async def chat_api(chat_message: ChatMessageRequest):
    user_query = chat_message.message.strip()
    if not user_query:
        return JSONResponse(content={"response": "Please enter a question.", "citations": []})

    # Retrieve credentials from core config
    google_key = config.GOOGLE_AI_STUDIO_API_KEY
    groq_key = config.GROQ_API_KEY

    # Graceful fallback logic if external APIs are missing
    if not google_key or not groq_key:
        return JSONResponse(content={
            "response": "Hello! I am your Baliraja AI Assistant. The RAG external API credentials (Google AI Studio / Groq API Keys) are currently unconfigured in the backend environment. Please configure your `.env` file to enable active knowledge base responses.",
            "citations": []
        })

    try:
        # 1. Generate query embedding using Google AI Studio adapter
        query_vector = get_embedding(user_query, is_query=True)

        # 2. Search Qdrant Vector Database
        chunks = []
        citations = []
        try:
            results = search(query_vector=query_vector, limit=3)
            for r in results:
                chunks.append(r.payload.get("text", ""))
                citations.append({
                    "document": r.payload.get("document_name", "Agriculture Advisory"),
                    "page": r.payload.get("page_number", 1)
                })
        except Exception as q_err:
            print(f"Qdrant query failed: {q_err}. Proceeding with empty context.")

        # 3. Assemble system prompt with retrieved chunks
        context_str = "\n\n".join(chunks) if chunks else "No additional context found in the local knowledge base."
        system_prompt = (
            "You are Baliraja, a helpful agriculture specialist AI assistant.\n"
            "Answer the farmer's question precisely using the provided local agricultural context when relevant.\n"
            "If the context does not contain the answer, use your pre-trained agricultural knowledge to reply, "
            "but make sure your advice is safe and helpful for crop cultivation.\n"
            "Cite sources from the context using [Source: Document Name, Page N] when utilizing it."
        )
        user_prompt = f"Context:\n{context_str}\n\nQuestion: {user_query}\nAnswer:"

        # 4. Generate answer via Groq LLM API wrapper
        answer = generate_completion(system_prompt=system_prompt, user_prompt=user_prompt)

        return JSONResponse(content={
            "response": answer,
            "citations": citations
        })

    except Exception as e:
        return JSONResponse(content={
            "response": f"An error occurred while processing your request: {str(e)}",
            "citations": []
        }, status_code=500)
