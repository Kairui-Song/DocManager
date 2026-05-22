import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

class Config:
    # 路径配置
    BASE_DIR = Path(__file__).parent.parent
    DATA_DIR = BASE_DIR / "data"
    UPLOAD_DIR = DATA_DIR / "uploads"
    VECTOR_DIR = DATA_DIR / "vectors"

    # Ollama配置
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")

    # Redis配置
    REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
    REDIS_TTL = 3600

    # 向量库配置
    VECTOR_STORE_TYPE = os.getenv("VECTOR_STORE", "chroma")
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    TOP_K_RETRIEVAL = 5

    # RAG配置
    ENABLE_RE_RANKING = False
    ENABLE_CRAG = True
    ENABLE_SELF_RAG = True

    # 检索配置
    HYBRID_SEARCH_WEIGHTS = (0.6, 0.4)
    ENABLE_WEB_SEARCH = True

    # 性能配置
    MAX_CONCURRENT_REQUESTS = 10
    REQUEST_TIMEOUT = 30
    STREAMING_CHUNK_SIZE = 100

    # 记忆配置
    MEMORY_TYPE = "dual"
    MAX_MEMORY_TOKENS = 4000

    # Agent配置
    AGENT_TYPE = "langgraph"
    MAX_AGENT_ITERATIONS = 5

    # 评估配置
    ENABLE_EVALUATION = True

    @classmethod
    def ensure_directories(cls):
        cls.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        cls.VECTOR_DIR.mkdir(parents=True, exist_ok=True)
