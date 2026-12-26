
from dataclasses import dataclass, field
from typing import Any


@dataclass
class RequestState:
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int

    prefill_cursor: int = 0
    generated_ids: list[int] = field(default_factory=list)
    past_key_values: Any = None
    cached_tokens: int = 0

    @property
    def prefill_done(self):
        return self.prefill_cursor == len(self.prompt_ids)

    @property
    def finished(self):
        return len(self.generated_ids) == self.output_tokens
