
import torch
from types import SimpleNamespace

from engine.model_loader import (
    load_model,
    TARGET_MODEL,
    TARGET_REVISION
)

from engine.baseline import BaselineEngine
from engine.oracle import greedy_oracle


def main():

    tokenizer, model = load_model(
        model_name=TARGET_MODEL,
        device="cuda",
        dtype=torch.float16,
        revision=TARGET_REVISION
    )

    print("Model loaded:", model.name_or_path)
    print("Device:", model.device)
    print("Precision:", model.dtype)

    context = SimpleNamespace(
        target=model,
        device="cuda",
        eos_id=tokenizer.eos_token_id,
        max_active=8
    )

    engine = BaselineEngine(context)

    requests = [
        {
            "request_id": "A",
            "arrival_ms": 0,
            "prompt_ids": [17] * 32,
            "output_tokens": 3
        },
        {
            "request_id": "B",
            "arrival_ms": 0,
            "prompt_ids": [21] * 145,
            "output_tokens": 3
        }
    ]

    received = {"A": [], "B": []}

    def emit(request_id, token_id):
        received[request_id].append(token_id)
        print("Committed:", request_id, token_id)

    engine.step(requests, emit)

    steps = 1

    while engine.active or engine.waiting:

        engine.step([], emit)
        steps += 1

        assert steps <= 20, "Engine failed to finish"

    print("\nChecking exact correctness:")

    for req in requests:

        expected = greedy_oracle(
            model,
            req["prompt_ids"],
            req["output_tokens"]
        )

        actual = received[req["request_id"]]

        print("Request:", req["request_id"])
        print("Expected:", expected)
        print("Actual:", actual)
        print("Exact match:", expected == actual)

        assert expected == actual

    print("\nTotal scheduler steps:", steps)
    print("Real-model correctness test passed.")


if __name__ == "__main__":
    main()
