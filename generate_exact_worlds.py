"""Regenerate the exact-observation panel from the original world sampling rule."""
import random
from replay import EDGES, connected, rows


def generate():
    seed = 106610000
    for probability in (0.5, 0.6, 0.7):
        counts = {False: 0, True: 0}
        while min(counts.values()) < 64:
            rng = random.Random(seed)
            states = [rng.random() < probability for _ in EDGES]
            label = connected([i for i, observed in enumerate(states) if observed])
            if counts[label] < 64:
                counts[label] += 1
                yield {"world": f"grid{seed}", "seed": str(seed),
                       "oracle": "".join("1" if x else "0" for x in states)}
            seed += 1


if __name__ == "__main__":
    generated = list(generate())
    assert generated == rows("replay_inputs/exact_edges.csv"), "Generated worlds differ from the reference panel"
    print("Regenerated 384 exact worlds from seeds, all 43,008 reference edge states matched.")

