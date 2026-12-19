from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult


class TokenTrackingCallback(BaseCallbackHandler):
    """Tracks input/output tokens per request. Create one instance per request."""

    def __init__(self, tenant_id: str, request_id: str):
        self.tenant_id = tenant_id
        self.request_id = request_id
        self.input_tokens = 0
        self.output_tokens = 0

    def on_llm_end(self, response: LLMResult, **kwargs) -> None:
        if response.llm_output and "usage" in response.llm_output:
            usage = response.llm_output["usage"]
            self.input_tokens += usage.get("prompt_tokens", 0)
            self.output_tokens += usage.get("completion_tokens", 0)
        # Also check response metadata (Ollama returns usage here)
        for gen_list in response.generations:
            for gen in gen_list:
                meta = getattr(gen, "generation_info", None) or {}
                if "prompt_eval_count" in meta:
                    self.input_tokens += meta.get("prompt_eval_count", 0)
                    self.output_tokens += meta.get("eval_count", 0)
