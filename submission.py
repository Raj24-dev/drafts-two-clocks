from engine.batched import BatchedEngine
from engine.optimized import OptimizedEngine


def make_engine(context, variant):

    if variant == "optimized":
        return BatchedEngine(context)

    if variant == "ablation":
        return OptimizedEngine(
            context,
            shortest_first=True
        )

    raise ValueError(f"Unknown variant: {variant}")
