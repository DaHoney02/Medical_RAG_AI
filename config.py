import os
from dotenv import load_dotenv

load_dotenv()


def get_required_env(name: str) -> str:
    """获取必填环境变量，未配置时明确报错。"""
    value = os.getenv(name)

    if not value or not value.strip():
        raise RuntimeError(f"缺少必要环境变量：{name}")

    return value.strip()


# =========================
# 大模型配置
# =========================

DASHSCOPE_API_KEY = get_required_env("DASHSCOPE_API_KEY")

LLM_MODEL = os.getenv("LLM_MODEL", "qwen-max")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "text-embedding-v3"
)


# =========================
# 向量数据库配置
# =========================

CHROMA_PERSIST_DIR = os.getenv(
    "CHROMA_PERSIST_DIR",
    "./chroma_persist"
)


# =========================
# Redis 配置
# =========================

REDIS_URL = os.getenv(
    "REDIS_URL",
    "redis://localhost:6379/0"
)


# =========================
# MySQL 配置
# =========================

MYSQL_HOST = os.getenv("MYSQL_HOST", "localhost")
MYSQL_PORT = int(os.getenv("MYSQL_PORT", "3306"))

MYSQL_USER = get_required_env("MYSQL_USER")
MYSQL_PASSWORD = get_required_env("MYSQL_PASSWORD")
MYSQL_DB = get_required_env("MYSQL_DB")



# =========================
# RAG 配置
# =========================

MEMORY_WINDOW = int(
    os.getenv("MEMORY_WINDOW", "6")
)

CACHE_TTL = int(
    os.getenv("CACHE_TTL", "3600")
)

CHUNK_SIZE = int(
    os.getenv("CHUNK_SIZE", "1000")
)

CHUNK_OVERLAP = int(
    os.getenv("CHUNK_OVERLAP", "200")
)

RETRIEVAL_TOP_K = int(
    os.getenv("RETRIEVAL_TOP_K", "8")
)
