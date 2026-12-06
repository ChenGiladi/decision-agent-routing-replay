"""Check both priorities against every exact 40-fact world outcome."""
import csv
import gzip
from collections import Counter
import json
import numpy as np
from generate_exact_worlds import generate
from replay import ROOT, decide, observations, opened, ranked_edges, router

def main():
    with gzip.open(ROOT / "sensitivity/outcomes.csv.gz", "rt", encoding="ascii") as data:
        reference = {(r["world"], r["priority"], r["topology"]): r for r in csv.DictReader(data)
                     if r["panel"] == "exact" and r["budget"] == "40"}
    resolved = Counter()
    strata = {}
    for world in generate():
        open_edges = opened(world["oracle"])
        terms = {}
        for policy in ("geometric", "hash"):
            order = ranked_edges(world["seed"], policy)
            observed = observations(order)
            for pairing in ("horizontal", "vertical", "diagonal"):
                retained, payload = router(order, observed, 40, pairing)
                answer = decide(retained, open_edges)
                row = reference.pop((world["world"], policy, pairing))
                assert row["answer"] == answer and payload == int(row["payload_bytes"]) == 856
                resolved[policy, pairing] += answer != "UNKNOWN"
                terms[policy, pairing] = int(answer != "UNKNOWN")
        interaction = (terms["geometric", "horizontal"] - terms["geometric", "diagonal"]
                       - terms["hash", "horizontal"] + terms["hash", "diagonal"])
        group = (float(row["probability"]), int(row["gold"]))
        strata.setdefault(group, []).append((world["world"], interaction))
    assert not reference
    for policy in ("geometric", "hash"):
        print(f"{policy} at 856 bytes: horizontal {resolved[policy,'horizontal']}/384, "
              f"diagonal {resolved[policy,'diagonal']}/384")
    config = json.loads((ROOT / "sensitivity/bootstrap.json").read_text())["exact"]
    rng = np.random.default_rng(config["bootstrap_seed"])
    draws = np.zeros(config["bootstrap_replicates"])
    observed = 0
    assert len(strata) == 6
    for group in sorted(strata):
        values = np.array([v for uid, v in sorted(strata[group])])
        assert len(values) == 64
        observed += values.sum()
        draws += values[rng.integers(0, len(values), size=(len(draws), len(values)))].sum(axis=1)
    lower, upper = np.quantile(draws * 100 / 384, [.025, .975])
    assert observed == 119 and np.allclose([lower, upper], [25.78125, 36.1979166666667])
    print(f"Exploratory difference of pairing effects {100*observed/384:+.2f} pp, "
          f"paired stratified 95% interval [{lower:.2f}, {upper:.2f}].")

if __name__ == "__main__":
    main()
