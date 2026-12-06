"""Recompute paired readout differences across the 512 shared semantic worlds."""
import numpy as np
from replay import rows


def main():
    worlds = rows("02_semantic_worlds.csv")
    assert len({w['world'] for w in worlds}) == len(worlds) == 512
    for other, seed, endpoints, counts in [
        ("linear", 207610703, (-3.3203125, 4.1015625), (51, 49, 274, 138)),
        ("logistic", 207610704, (-2.9296875, 2.5390625), (25, 26, 300, 161)),
    ]:
        clm = np.array([w["clm"] == "correct" for w in worlds])
        baseline = np.array([w[other] == "correct" for w in worlds])
        assert (sum(clm & ~baseline), sum(baseline & ~clm), sum(clm & baseline),
                sum(~clm & ~baseline)) == counts
        delta = clm.astype(int) - baseline.astype(int)
        rng = np.random.default_rng(seed)
        draws = np.zeros(20000)
        for label in ("False", "True"):
            values = delta[[w["gold_connected"] == label for w in worlds]]
            assert len(values) == 256
            draws += values[rng.integers(0, 256, size=(len(draws), 256))].sum(axis=1)
        lo, hi = np.quantile(100*draws / len(worlds), [0.025, 0.975])
        assert np.allclose([lo, hi], endpoints)
        print(f"CLM minus {other}: {delta.mean()*100:+.2f} pp, paired 95% interval [{lo:.2f}, {hi:.2f}].")


if __name__ == "__main__":
    main()
