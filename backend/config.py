"""Central configuration.

Loads settings from the environment (.env) so no secrets live in source.
Import these constants anywhere instead of calling os.getenv() all over.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Project root (the folder that holds backend/, data/, .env). Every path below is
# built from it, so commands work no matter which folder you run them from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")  # reads key=value pairs from the .env file into the environment

# LLM provider: Groq (free, fast, OpenAI-compatible). Get a key at
# https://console.groq.com -> API Keys.
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")

# Embeddings stay free and local — no provider needed.
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)

# Data, trained model and vector-store locations.
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "backend" / "models" / "artifacts"
PREDICTOR_PATH = ARTIFACTS_DIR / "predictor.joblib"
ENCYCLOPEDIA_DIR = str(PROJECT_ROOT / "chroma_db" / "encyclopedia")
SYMPTOM_DIR = str(PROJECT_ROOT / "chroma_db" / "symptoms")


def has_llm_key():
    """True only for a real key (not missing, not the .env.example placeholder)."""
    return bool(GROQ_API_KEY) and GROQ_API_KEY != "your-key-here"


def require_llm_key():
    """Fail loudly with a helpful message if the LLM key is missing."""
    if not has_llm_key():
        raise RuntimeError(
            "GROQ_API_KEY is not set. Get a free key at https://console.groq.com "
            "and add it to the .env file."
        )
