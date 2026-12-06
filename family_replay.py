"""Check the six-shape experiments from binary observations for all assignments."""
from collections import Counter
from itertools import permutations
from replay import (ROOT, connected, decide, observations, opened, ranked_edges,
                    require, rows, score, verify_files)


def incidence_patterns():
    masks = ((1,1,2,2),(1,1,2,3),(1,1,3,3),(1,2,3,3),(1,3,3,3),(3,3,3,3))
    patterns = []
    for shape in masks:
        pairs = Counter()
        for assignment in permutations(range(4)):
            sides = [tuple(sorted(assignment[w] for w in range(4) if shape[w] & bit)) for bit in (1,2)]
            pairs[tuple(sorted(sides))] += 1
        require(sum(pairs.values())==24,"Assignment count")
        patterns.append(pairs)
    return patterns


def replay_family():
    patterns = incidence_patterns()
    expected = rows("family/six_shape_outcomes.csv")
    counts = Counter()
    workloads = Counter()
    packets = {}
    panels = {"exact": rows("replay_inputs/exact_edges.csv")}
    for r in rows("replay_inputs/family_edges.csv"):
        panels.setdefault(r["panel"], []).append(r)
    for panel, worlds in panels.items():
        for world in worlds:
            values = {k:opened(world[k]) for k in ("oracle","model") if k in world}
            gold = connected(values["oracle"])
            for policy in ("geometric","hash"):
                order = ranked_edges(world["seed"],policy)
                worker_edges = list(map(set,observations(order)))
                reduced = {}
                for shape_index, pairings in enumerate(patterns):
                    for (left,right), repetitions in pairings.items():
                        for senders in (left,right):
                            if senders not in reduced:
                                known = set.union(*(worker_edges[w] for w in senders))
                                reduced[senders] = set([e for e in order if e in known][:40])
                        retained = reduced[left] | reduced[right]
                        sent_bytes = sum(4 + 4*len(worker_edges[w]) for w in left+right)
                        sent_bytes += 8 + 4*(len(reduced[left])+len(reduced[right]))
                        for backend, edge_values in values.items():
                            key = panel, backend, str(shape_index), policy
                            result = score(decide(retained,edge_values),gold)
                            counts[key,result] += repetitions
                            workloads[key] += repetitions
                            if key in packets:
                                require(packets[key] == sent_bytes, key)
                            packets[key] = sent_bytes
    require(len(workloads)==len(expected)==84,"Family conditions")
    for row in expected:
        key = tuple(row[k] for k in ("panel","backend","shape","priority"))
        require(workloads[key] == int(row["evaluations"]), key)
        require(packets[key] == int(row["packet_bytes"]), key)
        for status in ("correct","wrong","unknown"):
            require(counts[key,status] == int(row[status]), (key,status))
    print(f"Verified {sum(workloads.values()):,} assignment-level outcomes across four panels, six shapes, both priorities and all 24 assignments.")


if __name__=="__main__":
    verify_files()
    replay_family()

