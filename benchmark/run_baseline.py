
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from engine.model_loader import (
    load_model,
    TARGET_MODEL,
    TARGET_REVISION
)

from engine.baseline import BaselineEngine
from engine.oracle import greedy_oracle

from benchmark.replay import run_replay, warmup
from benchmark.metrics import calculate_metrics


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

    workloads = json.loads(
        Path("/content/public-inputs.json").read_text()
    )

    results = {}

    for name in ["burst", "pressure"]:

        requests = workloads[name]

        print("\nWorkload:", name)

        # Independent correctness reference.
        expected = {
            req["request_id"]: greedy_oracle(
                model,
                req["prompt_ids"],
                req["output_tokens"]
            )
            for req in requests
        }

        # Warmup outside timed replay.
        warmup(BaselineEngine(context))

        # Fresh engine state for measurement.
        engine = BaselineEngine(context)

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        result = run_replay(
            engine,
            requests,
            workload=name
        )

        result["peak_allocated_mib"] = (
            torch.cuda.max_memory_allocated() / 2**20
        )

        metrics = calculate_metrics(
            result,
            requests,
            expected
        )

        print(json.dumps(metrics, indent=2))

        results[name] = {
            "raw": result,
            "metrics": metrics
        }

    Path("results").mkdir(exist_ok=True)

    Path("results/baseline_smoke.json").write_text(
        json.dumps(results, indent=2)
    )

    print("\nBaseline experiment completed.")


if __name__ == "__main__":
    main()
