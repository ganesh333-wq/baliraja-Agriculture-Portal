from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
import backend.config as config

def get_client() -> QdrantClient:
    """
    Get configured QdrantClient.
    """
    return QdrantClient(url=config.QDRANT_URL)

def ensure_collection(collection_name: str = "baliraja_kb", vector_size: int = 768):
    """
    Ensure the target collection exists in Qdrant.
    """
    q_client = get_client()
    try:
        q_client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
        )
        print(f"Collection '{collection_name}' verified/created in Qdrant.")
    except Exception:
        # Already exists or connection warning (will log in debug)
        pass

def search(query_vector: list, collection_name: str = "baliraja_kb", limit: int = 3) -> list:
    """
    Search Qdrant for nearest points.
    """
    q_client = get_client()
    return q_client.search(
        collection_name=collection_name,
        query_vector=query_vector,
        limit=limit
    )

def upsert(points: list, collection_name: str = "baliraja_kb"):
    """
    Upsert list of points to Qdrant collection.
    """
    q_client = get_client()
    q_client.upsert(
        collection_name=collection_name,
        points=points
    )

def scroll(collection_name: str = "baliraja_kb", limit: int = 100, with_payload: bool = True) -> tuple:
    """
    Scroll points from Qdrant collection.
    """
    q_client = get_client()
    return q_client.scroll(
        collection_name=collection_name,
        limit=limit,
        with_payload=with_payload,
        with_vectors=False
    )
