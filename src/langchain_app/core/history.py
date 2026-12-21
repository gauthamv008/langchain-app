from langchain_redis import RedisChatMessageHistory
from langchain_core.messages import BaseMessage

REDIS_URL = "redis://localhost:6379"
HISTORY_TTL = 86400       # 24 hours in Redis
HISTORY_WINDOW = 10       # last N messages to send to LLM

# In-memory archive — demo only, replace with PostgreSQL in production
_archive_store: dict[str, list] = {}


def get_redis_history(user_id: str) -> RedisChatMessageHistory:
    return RedisChatMessageHistory(
        session_id=user_id,
        redis_url=REDIS_URL,
        ttl=HISTORY_TTL,
    )


def get_last_n_messages(user_id: str, n: int = HISTORY_WINDOW) -> list[BaseMessage]:
    """Load last N messages from Redis for this user."""
    try:
        history = get_redis_history(user_id)
        return history.messages[-n:]
    except Exception:
        return []   # Redis unavailable → proceed without history


def save_message_pair(user_id: str, question: str, answer: str) -> None:
    """Save question+answer to Redis (short-term) and in-memory archive (long-term)."""
    try:
        history = get_redis_history(user_id)
        history.add_user_message(question)
        history.add_ai_message(answer)
    except Exception:
        pass   # Redis unavailable → still archive in-memory

    _archive_store.setdefault(user_id, []).append({
        "question": question,
        "answer": answer,
    })


def get_full_archive(user_id: str) -> list[dict]:
    """Return full conversation archive for a user (in-memory, demo only)."""
    return _archive_store.get(user_id, [])
