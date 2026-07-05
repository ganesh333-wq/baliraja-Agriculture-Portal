import google.generativeai as genai
from groq import Groq
import backend.config as config

def get_embedding(text: str, is_query: bool = False) -> list:
    """
    Generate vector embedding using Google AI Studio API.
    """
    google_key = config.GOOGLE_AI_STUDIO_API_KEY
    if not google_key:
        raise ValueError("GOOGLE_AI_STUDIO_API_KEY is not set.")
    
    genai.configure(api_key=google_key)
    task_type = "retrieval_query" if is_query else "retrieval_document"
    
    embed_response = genai.embed_content(
        model="models/gemini-embedding-001",
        content=text,
        task_type=task_type
    )
    return embed_response['embedding']

def generate_completion(system_prompt: str, user_prompt: str, temperature: float = 0.3) -> str:
    """
    Generate completion text using Groq LLM API.
    """
    groq_key = config.GROQ_API_KEY
    if not groq_key:
        raise ValueError("GROQ_API_KEY is not set.")
        
    groq_client = Groq(api_key=groq_key)
    completion = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=temperature
    )
    return completion.choices[0].message.content
