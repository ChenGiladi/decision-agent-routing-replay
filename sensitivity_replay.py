"""Recompute the recorded routing sensitivity table, including its paired intervals."""
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "sensitivity"


def true_answer(row):
    return "YES" if row["gold"] == "1" else "NO"


def contrast(group, expected, config):
    ordered = sorted(group["horizontal"])
    first, second, vertical = [group[name] for name in ("horizontal", "diagonal", "vertical")]
    assert len(ordered) == int(expected["worlds"]) and set(ordered) == set(second) == set(vertical)
    flags = []
    strata = []
    for uid in ordered:
        rows = [arm[uid] for arm in (first, second, vertical)]
        assert len({(r["gold"], r["probability"]) for r in rows}) == 1
        flags.append([r["answer"] == true_answer(r) for r in rows])
        strata.append((float(rows[0]["probability"]), rows[0]["gold"]))
    flags = np.asarray(flags, dtype=int)
    for i, col in enumerate(("horizontal_correct", "diagonal_correct", "vertical_correct")):
        assert flags[:, i].sum() == int(expected[col])
    assert sum(first[i]["answer"] == vertical[i]["answer"] for i in ordered) == int(expected["horizontal_vertical_same_decision"])
    assert sum(first[i]["payload_bytes"] == second[i]["payload_bytes"] for i in ordered) == int(expected["horizontal_diagonal_same_payload"])
    difference = flags[:, 0] - flags[:, 1]
    rng = np.random.default_rng(config["bootstrap_seed"])
    replicates = config["bootstrap_replicates"]
    draws = np.zeros(replicates)
    keys = sorted(set(strata)) if expected["panel"] == "exact" else list(dict.fromkeys(strata))
    for key in keys:
        subset = difference[[i for i, k in enumerate(strata) if k == key]]
        draws += subset[rng.integers(0, len(subset), (replicates, len(subset)))].sum(axis=1)
    bounds = np.quantile(100 * draws / len(ordered), [.025, .975])
    assert np.allclose(bounds, [float(expected[k]) for k in ("lower95_pp", "upper95_pp")], atol=1e-9)
    assert abs(100*difference.mean() - float(expected["horizontal_diagonal_difference_pp"])) < 1e-9


def main():
    settings = json.loads((ROOT/"bootstrap.json").read_text(encoding="utf8"))
    groups = defaultdict(lambda: defaultdict(dict))
    with gzip.open(ROOT/"outcomes.csv.gz", "rt", encoding="ascii") as stream:
        for r in csv.DictReader(stream):
            key = tuple(r[k] for k in ("panel","assignment","backend","priority","budget"))
            arm = groups[key][r["topology"]]
            assert r["world"] not in arm
            arm[r["world"]] = r
    with (ROOT/"expected.csv").open(encoding="utf-8-sig", newline="") as stream:
        for e in csv.DictReader(stream):
            key = tuple(e[k] for k in ("panel","assignment","backend","priority","facts_per_packet"))
            contrast(groups.pop(key), e, settings[e["panel"]])
            if key[0]=="exact" and key[-1]=="40":
                print(f"{key[3]}: {e['horizontal_correct']} vs {e['diagonal_correct']} / {e['worlds']}; "
                      f"{float(e['horizontal_diagonal_difference_pp']):+.2f} points "
                      f"[{float(e['lower95_pp']):.2f}, {float(e['upper95_pp']):.2f}]")
    assert not groups
    print("All 228 paired comparisons and bootstrap intervals reproduced.")


if __name__ == "__main__":
    main()

