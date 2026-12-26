import json
from pathlib import Path
from types import SimpleNamespace

import torch
from engine.baseline import BaselineEngine


def test_canary():

    fixture = json.loads(
        Path("adapter-canary.json").read_text()
    )

    class FakeModel:

        def __call__(
            self, input_ids, attention_mask,
            past_key_values, use_cache
        ):
            step = (
                0 if past_key_values is None
                else past_key_values
            )

            logits = torch.tensor(
                fixture["next_token_logits"][step],
                dtype=torch.float32
            )

            return SimpleNamespace(
                logits=logits.reshape(1, 1, -1),
                past_key_values=step + 1
            )

    context = SimpleNamespace(
        target=FakeModel(),
        device="cpu",
        eos_id=fixture["eos_id"],
        max_active=8
    )

    engine = BaselineEngine(context)
    received = []

    def emit(request_id, token_id):
        assert request_id == fixture["request"]["request_id"]
        assert isinstance(token_id, int)

        received.append(token_id)

    engine.step([fixture["request"]], emit)

    for _ in range(3):
        engine.step([], emit)

    assert received == fixture["expected_token_ids"]
    assert not engine.active and not engine.waiting

    print("Canary passed:", received)


if __name__ == "__main__":
    test_canary()
