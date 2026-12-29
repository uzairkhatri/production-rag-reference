import os
from .generation import Generated
from .cost import TokenWindow
from .evidence import ABSTENTION, select_evidence
from .providers import ProviderPolicy,with_retries

class OpenAIGenerator:
    def __init__(self, client=None, model=None, policy=None, budget=None):
        self.policy = policy or ProviderPolicy(
            timeout_seconds=float(os.getenv("RAG_PROVIDER_TIMEOUT", "15")),
            max_retries=int(os.getenv("RAG_PROVIDER_RETRIES", "2")),
        )
        if budget is None and "RAG_PROVIDER_TPM" in os.environ:
            budget = TokenWindow(int(os.environ["RAG_PROVIDER_TPM"]))
        self.budget = budget
        if client is None:
            from openai import OpenAI
            client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        # Every transport attempt must pass through our retry and reservation loop.
        if hasattr(client, "with_options"):
            client = client.with_options(timeout=self.policy.timeout_seconds, max_retries=0)
        self.client = client
        self.model = model or os.getenv("RAG_OPENAI_MODEL", "gpt-5-mini")

    def generate(self,question,hits,max_words):
        evidence = select_evidence(question, hits, max_words)
        if not evidence.passages:
            return Generated(ABSTENTION, (), evidence.reason)
        context="\n\n".join(f"[{i+1}] {p.text}" for i,p in enumerate(evidence.passages))
        prompt=("Answer only from the supplied context. If the context is insufficient, say so. "
                "Do not invent sources.\n\nQuestion: "+question+"\n\nContext:\n"+context)
        output_limit = max(64, min(1200, max_words * 2))
        reservation = len(prompt.encode("utf-8")) + output_limit

        def call():
            if self.budget is not None:
                self.budget.reserve(reservation)
            response=self.client.responses.create(model=self.model,input=prompt,max_output_tokens=output_limit)
            return response.output_text
        text=with_retries(call,self.policy)
        return Generated(text,tuple(p.hit for p in evidence.passages),evidence.reason)
