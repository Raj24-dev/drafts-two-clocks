
import torch
import torch.nn.functional as F

from transformers import DynamicCache
from .optimized import OptimizedEngine


class BatchedEngine(OptimizedEngine):

    def __init__(self, context):

        super().__init__(context, shortest_first=True)

        self.batched_forwards = 0
        self.decode_forwards_saved = 0

    def _decode_active(self, emit):

        requests = [
            req for req in self.active
            if req.prefill_done and not req.finished
        ]

        # No batching is needed for a single request.
        if len(requests) < 2:
            return super()._decode_active(emit)

        lengths = [
            req.cached_tokens for req in requests
        ]

        max_length = max(lengths)

        padding = [
            max_length - length
            for length in lengths
        ]

        input_ids = torch.tensor(
            [
                [req.generated_ids[-1]]
                for req in requests
            ],
            dtype=torch.long,
            device=self.device
        )

        attention_mask = torch.tensor(
            [
                [0] * pad + [1] * (length + 1)
                for pad, length in zip(padding, lengths)
            ],
            dtype=torch.long,
            device=self.device
        )

        position_ids = torch.tensor(
            [[length] for length in lengths],
            dtype=torch.long,
            device=self.device
        )

        # Merge individual request KV caches.
        batch_cache = DynamicCache(
            config=self.model.config
        )

        num_layers = len(
            requests[0].past_key_values.layers
        )

        for layer_idx in range(num_layers):

            keys = []
            values = []

            for req, pad, length in zip(
                requests, padding, lengths
            ):

                layer = req.past_key_values.layers[layer_idx]

                assert layer.keys.shape[-2] == length

                keys.append(
                    F.pad(layer.keys, (0, 0, pad, 0))
                )

                values.append(
                    F.pad(layer.values, (0, 0, pad, 0))
                )

            batch_cache.update(
                torch.cat(keys, dim=0),
                torch.cat(values, dim=0),
                layer_idx
            )

        # One forward for all decoding requests.
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=batch_cache,
            use_cache=True
        )

        tokens = outputs.logits[:, -1, :].argmax(
            dim=-1
        ).tolist()

        # Commit tokens as soon as they are host-ready.
        for req, token in zip(requests, tokens):

            req.generated_ids.append(token)
            emit(req.request_id, token)

        # Split the updated cache into independent caches.
        for i, req in enumerate(requests):

            if req.finished:
                continue

            for layer_idx in range(num_layers):

                source = outputs.past_key_values.layers[layer_idx]
                target = req.past_key_values.layers[layer_idx]

                target.keys = source.keys[
                    i:i+1, :, padding[i]:, :
                ].clone()

                target.values = source.values[
                    i:i+1, :, padding[i]:, :
                ].clone()

            req.cached_tokens += 1

        self.batched_forwards += 1

        self.decode_forwards_saved += (
            len(requests) - 1
        )
