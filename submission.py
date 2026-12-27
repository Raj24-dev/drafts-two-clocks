from engine.optimized import OptimizedEngine


def make_engine(context, variant):

    if variant == "optimized":
        return OptimizedEngine(
            context,
            shortest_first=True
        )

    if variant == "ablation":
        return OptimizedEngine(
            context,
            shortest_first=False
        )

    raise ValueError(f"Unknown variant: {variant}")
