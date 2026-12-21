import logging
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import HumanMessage, AIMessage
from .config import TenantConfig
from .retry import llm_retry
from .tokens import TokenTrackingCallback

logger = logging.getLogger(__name__)


def build_llm(config: TenantConfig) -> BaseChatModel:
    """Build the LLM for a given tenant config. Lightweight — safe to call per request."""
    if config.provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=config.model,
            base_url=config.base_url,
            temperature=config.temperature,
        )
    elif config.provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=config.model,
            api_key=config.api_key.get_secret_value() if config.api_key else None,
            temperature=config.temperature,
        )
    elif config.provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=config.model,
            api_key=config.api_key.get_secret_value() if config.api_key else None,
        )
    elif config.provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=config.model,
            google_api_key=config.api_key.get_secret_value() if config.api_key else None,
        )
    raise ValueError(f"Unsupported provider: {config.provider}")


async def ainvoke_with_retry(
    config: TenantConfig,
    question: str,
    request_id: str,
) -> tuple[str, TokenTrackingCallback]:
    """
    Async LLM call with retry and fallback.
    - Retry: up to 3 attempts on transient network errors (same model)
    - Fallback: switches to fallback_model if all retries fail
    Returns (answer, token_tracker).
    """
    tracker = TokenTrackingCallback(config.tenant_id, request_id)
    runnable_config = RunnableConfig(callbacks=[tracker])

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant."),
        ("human", "{question}"),
    ])
    parser = StrOutputParser()

    @llm_retry
    async def _invoke(llm: BaseChatModel) -> str:
        chain = prompt | llm | parser
        return await chain.ainvoke({"question": question}, config=runnable_config)

    # Try primary provider
    try:
        llm = build_llm(config)
        result = await _invoke(llm)
        return result, tracker
    except Exception as primary_error:
        if config.fallback_model:
            logger.warning(
                "primary_llm_failed_switching_to_fallback",
                extra={
                    "tenant": config.tenant_id,
                    "primary_model": config.model,
                    "fallback_model": config.fallback_model,
                    "error": str(primary_error),
                },
            )
            fallback_config = config.model_copy(update={
                "model": config.fallback_model,
                "provider": config.fallback_provider or config.provider,
            })
            llm = build_llm(fallback_config)
            result = await _invoke(llm)
            return result, tracker
        raise


async def ainvoke_with_history_and_rag(
    config: TenantConfig,
    question: str,
    user_id: str,
    request_id: str,
    rag_context: str = "",
) -> tuple[str, TokenTrackingCallback]:
    """
    Full contextual chat:
    1. Load last 10 messages from Redis
    2. Inject RAG context into system prompt
    3. Send history + context + question to LLM
    4. Save question+answer back to Redis + archive
    """
    from .history import get_last_n_messages, save_message_pair

    # Step 1 — load recent history from Redis
    recent_messages = get_last_n_messages(user_id, n=10)

    # Step 2+3 — build prompt: system (with RAG context) + history + new question
    messages = [
        ("system", "You are a helpful assistant.\n\nRelevant context:\n{rag_context}"),
    ]
    # Inject history messages (Human/AI turns)
    for msg in recent_messages:
        if isinstance(msg, HumanMessage):
            messages.append(("human", msg.content))
        elif isinstance(msg, AIMessage):
            messages.append(("ai", msg.content))

    messages.append(("human", "{question}"))
    prompt = ChatPromptTemplate.from_messages(messages)

    tracker = TokenTrackingCallback(config.tenant_id, request_id)
    runnable_config = RunnableConfig(callbacks=[tracker])
    llm = build_llm(config)
    chain = prompt | llm | StrOutputParser()

    @llm_retry
    async def _invoke():
        return await chain.ainvoke(
            {"question": question, "rag_context": rag_context or "No additional context."},
            config=runnable_config,
        )

    answer = await _invoke()

    # Step 4 — save to Redis + in-memory archive
    save_message_pair(user_id, question, answer)

    return answer, tracker
