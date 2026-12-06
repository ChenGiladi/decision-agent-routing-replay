"""Describe the exact 40-fact pairing results by sampling stratum."""
import csv
import gzip
from collections import defaultdict
from replay import ROOT


def main():
    groups = defaultdict(lambda: defaultdict(dict))
    with gzip.open(ROOT / "sensitivity/outcomes.csv.gz", "rt", encoding="ascii") as data:
        for r in csv.DictReader(data):
            if (r["panel"], r["budget"]) == ("exact", "40") and r["topology"] in ("horizontal", "diagonal"):
                cell = (r["priority"], r["probability"], r["gold"])
                groups[cell][r["world"]][r["topology"]] = r["answer"] != "UNKNOWN"
    print("priority,p,gold,n,horizontal_only,diagonal_only,both,neither")
    for (priority, probability, gold), worlds in sorted(groups.items()):
        pairs = [(v["horizontal"], v["diagonal"]) for v in worlds.values()]
        assert len(pairs) == 64
        categories = [(True,False),(False,True),(True,True),(False,False)]
        print(",".join(map(str,[priority, probability, gold, len(pairs), *(pairs.count(k) for k in categories)])))
    assert len(groups) == 12


if __name__ == "__main__":
    main()
