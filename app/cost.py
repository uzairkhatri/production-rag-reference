from dataclasses import dataclass
@dataclass(frozen=True)
class Usage:
    estimated_input_tokens:int
    estimated_cost_usd:float
def estimate_usage(words:int,cost_per_1k_tokens:float=0.0)->Usage:
    tokens=max(0,round(words*1.33))
    return Usage(tokens,(tokens/1000)*cost_per_1k_tokens)


class BudgetExceeded(RuntimeError):
    """No provider request was sent for this attempt."""


class TokenWindow:
    """Thread-safe rolling 60-second limit shared by one generator instance."""

    def __init__(self, limit, clock=None):
        from collections import deque
        from threading import Lock
        from time import monotonic

        if type(limit) is not int or limit <= 0:
            raise ValueError("RAG_PROVIDER_TPM must be a positive integer")
        self.limit = limit
        self.clock = clock or monotonic
        self.lock = Lock()
        self.entries = deque()
        self.used = 0

    def reserve(self, amount):
        if type(amount) is not int or amount <= 0:
            raise ValueError("Expected a positive token reservation")
        with self.lock:
            now = self.clock()
            while self.entries and now - self.entries[0][0] >= 60:
                self.used -= self.entries.popleft()[1]
            if self.used + amount > self.limit:
                raise BudgetExceeded("Provider token budget exhausted")
            self.entries.append((now, amount))
            self.used += amount
