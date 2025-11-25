import os
from typing import List
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class Settings:
    """Application settings loaded from environment variables"""
    
    # Redis Configuration
    REDIS_HOST: str = os.getenv("REDIS_HOST", "localhost")
    REDIS_PORT: int = int(os.getenv("REDIS_PORT", "6379"))
    REDIS_DB: int = int(os.getenv("REDIS_DB", "0"))
    
    # Model Configuration
    MODEL_PATH: str = os.getenv("MODEL_PATH", "./arch-compliance-lora/final")
    BASE_MODEL: str = os.getenv("BASE_MODEL", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    OFFLOAD_FOLDER: str = os.getenv("OFFLOAD_FOLDER", "./offload")
    
    # Generation Parameters
    MAX_NEW_TOKENS: int = int(os.getenv("MAX_NEW_TOKENS", "512"))
    TEMPERATURE: float = float(os.getenv("TEMPERATURE", "0.3"))
    TOP_P: float = float(os.getenv("TOP_P", "0.9"))
    REPETITION_PENALTY: float = float(os.getenv("REPETITION_PENALTY", "1.3"))
    NO_REPEAT_NGRAM_SIZE: int = int(os.getenv("NO_REPEAT_NGRAM_SIZE", "4"))
    
    # API Configuration
    API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
    API_PORT: int = int(os.getenv("API_PORT", "5000"))
    
    # Limits
    MAX_FILE_LENGTH: int = int(os.getenv("MAX_FILE_LENGTH", "2000"))
    MAX_ISSUES: int = int(os.getenv("MAX_ISSUES", "15"))
    MAX_RECOMMENDATIONS: int = int(os.getenv("MAX_RECOMMENDATIONS", "10"))
    MAX_INPUT_LENGTH: int = int(os.getenv("MAX_INPUT_LENGTH", "4096"))
    
    # Supported Architectures
    SUPPORTED_ARCHITECTURES: List[str] = [
        "3-layered",
        "hexagonal",
        "clean",
        "mvc",
        "event-driven",
        "microservices",
        "repository-pattern"
    ]


# Create singleton instance
settings = Settings()