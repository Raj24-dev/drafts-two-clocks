
import random
import torch

from types import SimpleNamespace

from engine.model_loader import (
    load_model,
    TARGET_MODEL,
    TARGET_REVISION
)

from engine.oracle import greedy_oracle
from benchmark.replay import run_replay
from submission import make_engine


def main():

    tokenizer, model = load_model(
        model_name=TARGET_MODEL,
        device="cuda",
        dtype=torch.float16,
        revision=TARGET_REVISION
    )

    context = SimpleNamespace(
        target=model,
        device="cuda",
        eos_id=tokenizer.eos_token_id,
        max_active=8
    )

    rng = random.Random(42)

    vocabulary = sorted(
        set(tokenizer.get_vocab().values())
    )

    shared_prefix = rng.choices(
        vocabulary,
        k=768
    )

    lengths = [
        1, 127, 128, 129, 145, 256,
        257, 512, 511, 767, 768, 32
    ]

    requests = []

    for i in range(24):

        length = lengths[i % len(lengths)]

        prompt = (
            shared_prefix[:length]
            if i % 3 == 0
            else rng.choices(vocabulary, k=length)
        )

        requests.append({
            "request_id": f"stress-{i}",
            "arrival_ms": 0 if i < 12 else i * 10,
            "prompt_ids": prompt,
            "output_tokens": rng.choice(
                [1, 3, 8, 16, 32]
            )
        })

    expected = {
        req["request_id"]: greedy_oracle(
            model,
            req["prompt_ids"],
            req["output_tokens"]
        )
        for req in requests
    }

    engine = make_engine(context, "optimized")

    result = run_replay(
        engine,
        requests,
        workload="burst"
    )

    actual = result["token_ids"]

    exact = 0

    for rid in expected:

        if actual[rid] == expected[rid]:

            exact += 1

        else:

            print("Mismatch:", rid)

            for i, (a, b) in enumerate(
                zip(actual[rid], expected[rid])
            ):

                if a != b:
                    print("First mismatch position:", i)
                    print("Actual:", a)
                    print("Expected:", b)
                    break

    print("Exact requests:", exact, "/", len(requests))

    assert exact == len(requests)

    print("Stress test passed.")


if __name__ == "__main__":
    main()
