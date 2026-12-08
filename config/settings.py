"""
Centralized Configuration for MNIT Hybrid RAG Project
"""
import os
from dotenv import load_dotenv

# Base Project Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load Environment Variables from config/.env or workspace root .env
load_dotenv(os.path.join(BASE_DIR, "config", ".env"), override=True)
load_dotenv(os.path.join(BASE_DIR, ".env"), override=True)

# API Keys
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")

# Directory Paths
DATA_DIR = os.path.join(BASE_DIR, "data")
MNIT_DATA_PATH = os.path.join(DATA_DIR, "mnit_data")
DATASETS_DIR = os.path.join(DATA_DIR, "datasets")
QA_DATASET_CSV = os.path.join(DATASETS_DIR, "evaluation_qa_dataset.csv")

VECTORSTORE_DIR = os.path.join(BASE_DIR, "vectorstore")
CHROMA_PERSIST_DIR = os.path.join(VECTORSTORE_DIR, "chroma_db")

EVALUATION_DIR = os.path.join(BASE_DIR, "evaluation")
EVAL_RESULTS_DIR = os.path.join(EVALUATION_DIR, "results")
EVAL_CHARTS_DIR = os.path.join(EVALUATION_DIR, "charts")

DOCS_DIR = os.path.join(BASE_DIR, "docs")
WEB_STATIC_DIR = os.path.join(BASE_DIR, "src", "web", "static")

# Model Configuration
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = os.getenv("LLM_MODEL", "qwen/qwen3.8-27b")
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K_RETRIEVAL = 5

# Ensure critical directories exist
for path in [DATA_DIR, MNIT_DATA_PATH, DATASETS_DIR, VECTORSTORE_DIR, EVALUATION_DIR, EVAL_RESULTS_DIR, EVAL_CHARTS_DIR, DOCS_DIR, WEB_STATIC_DIR]:
    os.makedirs(path, exist_ok=True)
