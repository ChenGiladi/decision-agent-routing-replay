"""Recompute the paired-seed analysis and the largest cached-routing comparison."""
import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

import scale_protocol as protocol

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SHAPES = ("star", "balanced_binary", "modules8", "binary_chain")


def check(ok, explanation):
    if not ok:
        raise ValueError(explanation)


def verify_files():
    for line in (ROOT / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        expected, name = line.split("  ", 1)
        value = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        check(value == expected, "Input checksum mismatch: " + name)


def primary_eight_by_eight_edges(seed, edges):
    """The small-grid priority uses seed:edge and overlapping quadrant views."""
    def region(vertex):
        row, col = divmod(vertex, 8)
        return 2 * (row // 4) + col // 4

    def rank(index):
        u, v = edges[index]
        return (abs(u // 8 + v // 8 - u % 8 - v % 8),
                hashlib.sha256(f"{seed}:{index}".encode("ascii")).digest(), index)
    ordered = sorted(range(len(edges)), key=rank)
    views = [set(i for i in ordered if w in (region(edges[i][0]), region(edges[i][1])))
             for w in range(4)]
    retained = set()
    intermediate_counts = []
    for first, second in ((0, 1), (2, 3)):
        merged = views[first] | views[second]
        intermediate = [i for i in ordered if i in merged][:40]
        intermediate_counts.append(len(intermediate))
        retained.update(intermediate)
    check(all(len(v) == 32 for v in views), "Quadrant size mismatch")
    check(6 * 4 + 4 * (sum(map(len, views)) + sum(intermediate_counts)) == 856,
          "Primary panel byte count mismatch")
    return retained


def seed_analysis():
    with np.load(DATA / "seed_edges.npz", allow_pickle=False) as archive:
        seeds = archive["training_seed"].tolist()
        truth = archive["truth"]
        world_seeds = archive["world_seed"]
        connected = archive["reference_connected"].astype(bool)
        check(seeds == list(range(310071, 310081)), "Training seeds mismatch")
        graph = protocol.grid(8)
        kept = [primary_eight_by_eight_edges(int(s), graph) for s in world_seeds]
        for values, label in zip(truth, connected):
            check(protocol.reachable(8, graph, values) == label, "Reference grid mismatch")
        statuses = {}
        for model in ("clm", "linear"):
            # Codes describe the final decision on this world: 0 unknown, 1 wrong, 2 correct.
            prediction = archive[model]
            observed = np.zeros((len(seeds), len(connected)), dtype=np.uint8)
            for si in range(len(seeds)):
                for wi, label in enumerate(connected):
                    answer = protocol.decide(8, graph, prediction[si, wi], kept[wi])
                    if answer != "UNKNOWN":
                        observed[si, wi] = 2 if (answer == "YES") == label else 1
            check(np.array_equal(observed, archive[model + "_status"]),
                  "A recomputed world status differed for " + model)
            statuses[model] = (observed == 2).astype(np.int8)

    difference = statuses["clm"] - statuses["linear"]
    means = difference.mean(axis=1)
    replicates = 20_000
    rng = np.random.default_rng(310089)
    seed_indices = rng.integers(0, len(seeds), size=(replicates, len(seeds)))
    conditional = means[seed_indices].mean(axis=1)
    groups = [np.flatnonzero(connected == value) for value in (False, True)]
    check([len(g) for g in groups] == [256, 256], "World truth strata mismatch")
    rng = np.random.default_rng(310090)
    crossed = np.empty(replicates)
    for j in range(replicates):
        seed_sample = rng.integers(0, len(seeds), size=len(seeds))
        world_sample = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        crossed[j] = difference[np.ix_(seed_sample, world_sample)].mean()
    result = {"paired_training_seeds": len(seeds), "distinct_worlds": len(connected),
              "mean_correct_worlds": {key: value.sum(axis=1).mean().item() for key,value in statuses.items()},
              "clm_minus_linear_percentage_points": means.mean().item() * 100,
              "conditional_interval_pp": (100 * np.quantile(conditional, [0.025,0.975])).tolist(),
              "exploratory_crossed_interval_pp": (100 * np.quantile(crossed, [0.025,0.975])).tolist()}
    check(result["mean_correct_worlds"] == {"clm":322.5, "linear":322.2}, "Seed means mismatch")
    np.testing.assert_allclose(result["conditional_interval_pp"], [-0.4296875,0.48828125], atol=1e-10)
    np.testing.assert_allclose(result["exploratory_crossed_interval_pp"], [-3.65234375,3.73046875], atol=1e-10)
    return result


def scale_analysis():
    with np.load(DATA / "scale_edges.npz", allow_pickle=False) as archive:
        seeds = archive["seed"].tolist()
        blocks = archive["block"].tolist()
        truth = archive["truth"]
        predictions = archive["logistic"]
        indices = archive["assessment_row"]
    check(blocks == list(range(24)) and np.unique(indices).size == 47616, "Scale blocks overlap")
    with gzip.open(DATA / "split_indices.csv.gz","rt",encoding="ascii",newline="") as src:
        labels = [int(row["three_way_label"]) for row in csv.DictReader(src) if row["panel"]=="assessment"]
    check(np.array_equal(np.asarray(labels)[indices]==0,truth.astype(bool)),"Source label allocation mismatch")
    grid = protocol.grid(32)
    workers = 512
    # Edge ownership and the tie-breaking priority are frozen across these 24 blocks.
    groups = protocol.allocate(32, workers, "morton", 307610703, 0)
    order = protocol.priority(32, 307610705)
    star = protocol.graph(workers, "star")
    ceiling = 2 * protocol.traffic(star, groups, len(grid))[0]
    check(ceiling == 23936, "Scale ceiling mismatch")
    rows = {}
    supported_chain_cuts = []
    for shape in SHAPES:
        graph = protocol.graph(workers,shape)
        capacity = protocol.choose_cap(graph,groups,ceiling,len(grid))
        routing = protocol.route(graph, groups, capacity, order)
        retained = routing["final"]
        statuses = Counter()
        for bi, block in enumerate(blocks):
            gold = "YES" if block % 2 == 0 else "NO"
            regenerated, _ = protocol.generate_world(32,seeds[bi],gold,0.6)
            check(np.array_equal(regenerated,truth[bi]), "Generated world mismatch")
            result = protocol.decide(32,grid,predictions[bi],retained)
            statuses["unknown" if result=="UNKNOWN" else "correct" if gold==result else "wrong"] += 1
            if shape=="binary_chain" and gold==result=="NO":
                check({1952,1983} <= set(retained) and not any(predictions[bi,[1952,1983]]) and
                      not any(truth[bi,[1952,1983]]), "Target-cut witness mismatch")
                supported_chain_cuts.append(block)
        rows[shape] = {"correct":statuses["correct"],"wrong":statuses["wrong"],"unknown":statuses["unknown"],
                       "bytes":routing["total_bytes"],"final_facts":len(retained),"packet_cap":capacity,
                       "logical_nodes":graph["agents"]}
    expected = {"star":(18,6,0,11968,1984),"balanced_binary":(0,0,24,19418,6),
                "modules8":(18,6,0,22144,1984),"binary_chain":(5,0,19,19418,6)}
    for key, numbers in expected.items():
        check(tuple(rows[key][v] for v in ("correct","wrong","unknown","bytes","final_facts"))==numbers,
              key+" aggregate mismatch")
    check(supported_chain_cuts==[7,9,13,19,21],"Secondary chain cut blocks mismatch")
    return {"grid_side":32,"workers":workers,"paired_source_blocks":24,"shared_byte_ceiling":ceiling,
            "outcomes":rows,"balanced_minus_modules8_correct_percentage_points":
            100*(rows["balanced_binary"]["correct"]-rows["modules8"]["correct"])/len(blocks),
            "supported_chain_cut_blocks":supported_chain_cuts}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope",choices=("all","seed","scale"),default="all")
    args=parser.parse_args()
    if not __debug__:
        parser.error("Run with ordinary Python so protocol assertions execute.")
    verify_files()
    results={}
    if args.scope in ("seed","all"):
        results["training_seeds"]=seed_analysis()
    if args.scope in ("scale","all"):
        results["large_grid"]=scale_analysis()
    print(json.dumps(results,indent=2))

