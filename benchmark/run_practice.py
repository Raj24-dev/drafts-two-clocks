
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import transformers

from engine.model_loader import (
    load_model,
    TARGET_MODEL,
    TARGET_REVISION
)

from engine.baseline import BaselineEngine
from engine.oracle import greedy_oracle

from benchmark.replay import run_replay, warmup
from benchmark.metrics import calculate_metrics

from submission import make_engine


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--trials",
        type=int,
        choices=[1, 3],
        default=3
    )

    parser.add_argument(
        "--inputs",
        default="/content/public-inputs.json"
    )

    args = parser.parse_args()

    assert torch.cuda.device_count() == 1

    gpu = torch.cuda.get_device_name(0)
    assert gpu.split()[-1] == "T4", gpu

    assert torch.__version__ == "2.12.0+cu126"
    assert transformers.__version__ == "5.15.1"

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
        Path(args.inputs).read_text()
    )

    results = {
        "environment": {
            "gpu": gpu,
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "target_revision": TARGET_REVISION
        },
        "workloads": {}
    }

    Path("results").mkdir(exist_ok=True)

    output_path = Path(
        "results/practice.json"
        if args.trials == 3
        else "results/practice_smoke.json"
    )

    def create_engine(variant):

        if variant == "baseline":
            return BaselineEngine(context)

        return make_engine(context, variant)

    for name in ["burst", "pressure"]:

        requests = workloads[name]

        expected = {
            req["request_id"]: greedy_oracle(
                model,
                req["prompt_ids"],
                req["output_tokens"]
            )
            for req in requests
        }

        results["workloads"][name] = {}

        for variant in [
            "baseline",
            "optimized",
            "ablation"
        ]:

            trials = []

            results["workloads"][name][variant] = {
                "trials": trials
            }

            for trial in range(args.trials):

                print(
                    "\nWorkload:", name,
                    "Variant:", variant,
                    "Trial:", trial + 1
                )

                warmup(create_engine(variant))

                engine = create_engine(variant)

                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

                result = run_replay(
                    engine,
                    requests,
                    workload=name
                )

                result["peak_allocated_mib"] = (
                    torch.cuda.max_memory_allocated()
                    / 2**20
                )

                metrics = calculate_metrics(
                    result,
                    requests,
                    expected
                )

                print(json.dumps(metrics, indent=2))

                print(
                    "Pruned prefills:",
                    getattr(engine, "pruned_prefills", 0)
                )

                print(
                    "Prefill reorders:",
                    getattr(engine, "prefill_reorders", 0)
                )
                print(
                     "Batched forwards:",
                     getattr(engine, "batched_forwards", 0)
                     )

                print(
                     "Decode forwards saved:",
                      getattr(engine, "decode_forwards_saved", 0)
                     )
                trials.append(result)

                output_path.write_text(
                    json.dumps(results, indent=2)
                )

                assert (
                    metrics["exact_request_fraction"] == 1.0
                ), "Token mismatch detected"

    print("\nSaved:", output_path)

    


if __name__ == "__main__":
    main()
