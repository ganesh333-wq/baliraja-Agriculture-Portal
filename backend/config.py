import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
# Root project directory resolution
root_dir = Path(__file__).resolve().parent.parent
env_path = root_dir / ".env"
load_dotenv(dotenv_path=env_path)

# Weather API Key (OpenWeatherMap)
WEATHER_API_KEY = os.getenv("WEATHER_API_KEY", "9d7cde1f6d07ec55650544be1631307e")

# RAG External API Keys
GOOGLE_AI_STUDIO_API_KEY = os.getenv("GOOGLE_AI_STUDIO_API_KEY", "")
VOYAGE_AI_API_KEY = os.getenv("VOYAGE_AI_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# Database & Cache Connection URLs
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://baliraja:secret@localhost:5432/baliraja")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")

# Security Configuration
JWT_SECRET = os.getenv("JWT_SECRET", "default_jwt_secret_token_change_in_production")
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30"))

# ClamAV Configuration
CLAMAV_URL = os.getenv("CLAMAV_URL", "tcp://localhost:3310")
