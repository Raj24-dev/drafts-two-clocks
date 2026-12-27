
import torch
from .baseline import BaselineEngine


class OptimizedEngine(BaselineEngine):

    def __init__(self, context, shortest_first=True):

        super().__init__(context)

        self.shortest_first = shortest_first

        self.pruned_prefills = 0
        self.prefill_reorders = 0

    def _select_prefill(self):

        candidates = [
            req for req in self.active
            if not req.prefill_done
        ]

        if not candidates:
            return None

        if not self.shortest_first:
            return candidates[0]

        selected = min(
            candidates,
            key=lambda req: (
                len(req.prompt_ids) - req.prefill_cursor
            )
        )

        if selected is not candidates[0]:
            self.prefill_reorders += 1

        return selected

    def _forward(self, req, ids):

        partial_prefill = (
            not req.prefill_done
            and req.prefill_cursor + len(ids)
            < len(req.prompt_ids)
        )

        # Preserve original computation for final
        # prefill chunks and decode.
        if not partial_prefill:
            return super()._forward(req, ids)

        input_ids = torch.tensor(
            [ids],
            dtype=torch.long,
            device=self.device
        )

        attention_mask = torch.ones(
            (1, req.cached_tokens + len(ids)),
            dtype=torch.long,
            device=self.device
        )

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=req.past_key_values,
            use_cache=True,
            logits_to_keep=1
        )

        req.past_key_values = outputs.past_key_values
        req.cached_tokens += len(ids)

        self.pruned_prefills += 1

        return outputs.logits[:, -1, :]
