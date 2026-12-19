"""
Multi-tenant LLM routing with LangChain.

Each tenant has a config (stored in DB, config file, env, etc.)
that specifies which LLM provider + model to use.
The rest of the app code (chains, agents) stays the same.
"""

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()


# ─────────────────────────────────────────────
# LLM Factory — returns the right LLM for a tenant
# ─────────────────────────────────────────────
def get_llm_for_tenant(tenant_config: dict) -> BaseChatModel:
    provider = tenant_config["provider"]
    model = tenant_config["model"]

    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model)

    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model, api_key=tenant_config["api_key"])

    elif provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model, api_key=tenant_config["api_key"])

    elif provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model, google_api_key=tenant_config["api_key"])

    else:
        raise ValueError(f"Unsupported provider: {provider}")


# ─────────────────────────────────────────────
# Simulated tenant configs (in real app: load from DB)
# ─────────────────────────────────────────────
TENANT_CONFIGS = {
    "tenant_a": {"provider": "ollama",    "model": "mistral",         "api_key": None},
    "tenant_b": {"provider": "ollama",    "model": "qwen3:8b",        "api_key": None},
    # "tenant_c": {"provider": "openai",    "model": "gpt-4o",          "api_key": "sk-..."},
    # "tenant_d": {"provider": "anthropic", "model": "claude-opus-4-6", "api_key": "sk-ant-..."},
    # "tenant_e": {"provider": "google",    "model": "gemini-2.0-flash","api_key": "AIza..."},
}


# ─────────────────────────────────────────────
# Shared chain — same for ALL tenants
# ─────────────────────────────────────────────
def run_for_tenant(tenant_id: str, question: str):
    config = TENANT_CONFIGS[tenant_id]
    llm = get_llm_for_tenant(config)        # only this line changes per tenant

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant."),
        ("human", "{question}"),
    ])
    chain = prompt | llm | StrOutputParser()  # chain is identical for all tenants
    return chain.invoke({"question": question})


# ─────────────────────────────────────────────
# Demo
# ─────────────────────────────────────────────
if __name__ == "__main__":
    question = "What is LangChain in one sentence?"

    for tenant_id, config in TENANT_CONFIGS.items():
        print(f"\n── {tenant_id} ({config['provider']} / {config['model']}) ──")
        answer = run_for_tenant(tenant_id, question)
        print(answer)
