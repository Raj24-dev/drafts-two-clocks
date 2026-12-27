
from collections import deque
import torch
from .request import RequestState


class BaselineEngine:

    def __init__(self, context):
        self.model = context.target
        self.device = context.device
        self.max_active = context.max_active

        self.waiting = deque()
        self.active = []

        self.chunk_size = 128
    def _decode_active(self, emit):

        for req in self.active:

            if req.prefill_done and not req.finished:

                logits = self._forward(
                   req, [req.generated_ids[-1]]
                )

                self._commit(req, logits, emit)


    def _forward(self, req, ids):
        input_ids = torch.tensor(
            [ids], dtype=torch.long, device=self.device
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
            use_cache=True
        )

        req.past_key_values = outputs.past_key_values
        req.cached_tokens += len(ids)

        return outputs.logits[:, -1, :]

    def _commit(self, req, logits, emit):
        token = logits.argmax(dim=-1).item()

        req.generated_ids.append(token)
        emit(req.request_id, token)

    def _select_prefill(self):
      for req in self.active:
        if not req.prefill_done:
            return req

      return None
    
    @torch.inference_mode()
    def step(self, arrivals, emit):

        # 1. Add newly arrived requests.
        for arrival in arrivals:
            self.waiting.append(RequestState(**arrival))

        # 2. Admit requests using FIFO.
        while self.waiting and len(self.active) < self.max_active:
            self.active.append(self.waiting.popleft())

        # 3. Decode active requests.
        self._decode_active(emit)
        # 4. Process one prefill chunk.

        req = self._select_prefill()

        if req is not None:

            start = req.prefill_cursor

            end = min(
            start + self.chunk_size,
            len(req.prompt_ids)
            )

            logits = self._forward(
              req, req.prompt_ids[start:end]
            )

            req.prefill_cursor = end

            if req.prefill_done:
               self._commit(req, logits, emit)

        # 5. Remove completed requests.
        self.active = [
            req for req in self.active
            if not req.finished
        ]
