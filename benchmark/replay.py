
import time


def run_replay(engine, requests, workload="burst"):

    by_id = {r["request_id"]: r for r in requests}

    order = {
        r["request_id"]: i
        for i, r in enumerate(requests)
    }

    budgets = {
        rid: r["output_tokens"]
        for rid, r in by_id.items()
    }

    steady = {
        rid for rid, r in by_id.items()
        if r.get("steady", False)
    }

    token_ids = {rid: [] for rid in by_id}
    commit_ms = {rid: [] for rid in by_id}

    scheduled = {
        rid: r["arrival_ms"]
        for rid, r in by_id.items()
        if workload != "pressure" or rid in steady
    }

    delivered = set()
    step_counts = {}

    remaining = sum(budgets.values())
    trigger_ms = None

    start = time.perf_counter()

    def elapsed_ms():
        return (time.perf_counter() - start) * 1000

    def emit(rid, token_id):
        nonlocal trigger_ms, remaining

        now = elapsed_ms()

        if rid not in delivered or type(token_id) is not int:
            raise RuntimeError("Invalid token commit")

        if len(token_ids[rid]) >= budgets[rid]:
            raise RuntimeError("Too many output tokens")

        step_counts[rid] = step_counts.get(rid, 0) + 1

        if step_counts[rid] > 8:
            raise RuntimeError("More than eight commits in one step")

        token_ids[rid].append(token_id)
        commit_ms[rid].append(now)

        remaining -= 1

        # Streaming Pressure trigger.
        if (
            workload == "pressure"
            and trigger_ms is None
            and rid in steady
            and len(token_ids[rid]) == 4
        ):
            trigger_ms = now

            for other, row in by_id.items():
                if other not in steady:
                    scheduled[other] = (
                        trigger_ms + row["arrival_ms"]
                    )

    while remaining > 0:

        now = elapsed_ms()

        if now >= 90_000:
            raise TimeoutError("Replay exceeded 90 seconds")

        due = sorted(
            (
                rid for rid in scheduled
                if rid not in delivered
                and scheduled[rid] <= now
            ),
            key=lambda rid: (scheduled[rid], order[rid])
        )

        arrivals = [
            dict(
                request_id=rid,
                arrival_ms=scheduled[rid],
                prompt_ids=list(by_id[rid]["prompt_ids"]),
                output_tokens=budgets[rid]
            )
            for rid in due
        ]

        has_work = any(
            len(token_ids[rid]) < budgets[rid]
            for rid in delivered
        )

        # Wait only if there is no unfinished work.
        if not arrivals and not has_work:

            future = [
                t for rid, t in scheduled.items()
                if rid not in delivered
            ]

            if not future:
                raise RuntimeError("No work can be released")

            delay = max(
                0,
                min(min(future), 90_000) - elapsed_ms()
            )

            time.sleep(delay / 1000)
            continue

        delivered.update(due)
        step_counts.clear()

        engine.step(arrivals, emit)

        if elapsed_ms() >= 90_000:
            raise TimeoutError("Replay exceeded 90 seconds")

    return {
        "token_ids": token_ids,
        "scheduled_arrival_ms": scheduled,
        "commit_ms": commit_ms
    }


def warmup(engine):

    requests = [
        dict(
            request_id="warmup-a",
            arrival_ms=0,
            prompt_ids=[17] * 32,
            output_tokens=3
        ),
        dict(
            request_id="warmup-b",
            arrival_ms=0,
            prompt_ids=[21] * 160,
            output_tokens=3
        )
    ]

    run_replay(engine, requests)
