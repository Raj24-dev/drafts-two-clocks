import math

def p95(values):

    values = sorted(values)

    index = math.ceil(0.95 * len(values)) - 1

    return values[index]


def calculate_metrics(result, requests, expected):

    commits = result["commit_ms"]
    arrivals = result["scheduled_arrival_ms"]
    tokens = result["token_ids"]

    ids = [r["request_id"] for r in requests]

    ttft = [
        commits[rid][0] - arrivals[rid]
        for rid in ids
    ]

    metrics = {
        "exact_request_fraction": (
            sum(tokens[rid] == expected[rid] for rid in ids)
            / len(ids)
        ),

        "p95_ttft_ms": p95(ttft),

        "makespan_ms": (
            max(commits[rid][-1] for rid in ids)
            - min(arrivals.values())
        ),

        "peak_allocated_mib": result["peak_allocated_mib"]
    }

    steady = [
        r["request_id"]
        for r in requests
        if r.get("steady", False)
    ]

    if steady:

        worst_gaps = [
            max(
                b - a
                for a, b in zip(
                    commits[rid],
                    commits[rid][1:]
                )
            )
            for rid in steady
        ]

        metrics["p95_worst_gap_ms"] = p95(worst_gaps)

    return metrics
