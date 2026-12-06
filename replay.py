"""Replay the routing experiments from edge-level observations using Python 3.8+."""
import csv
import hashlib
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
SIDE = 8
EDGES = []
for row in range(SIDE):
    for col in range(SIDE):
        start = row * SIDE + col
        if col < SIDE - 1:
            EDGES.append((start, start + 1))
        if row < SIDE - 1:
            EDGES.append((start, start + SIDE))
PAIRS = {
    "horizontal": ((0, 1), (2, 3)),
    "vertical": ((0, 2), (1, 3)),
    "diagonal": ((0, 3), (1, 2)),
}
BUDGETS = (16, 24, 32, 40, 48, 64)
MODELS = ("oracle", "clm", "linear", "logistic")


def rows(file):
    with (ROOT / file).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def region(vertex):
    row, col = divmod(vertex, SIDE)
    return 2 * (row // 4) + col // 4


def observations(edge_order):
    return [[e for e in edge_order if worker in (region(EDGES[e][0]), region(EDGES[e][1]))]
            for worker in range(4)]


def ranked_edges(seed, policy):
    def key(i):
        u, v = EDGES[i]
        diagonal_distance = abs(u // SIDE + v // SIDE - u % SIDE - v % SIDE)
        tie_breaker = hashlib.sha256(f"{seed}:{i}".encode("ascii")).digest()
        return (diagonal_distance if policy == "geometric" else 0, tie_breaker, i)
    return sorted(range(len(EDGES)), key=key)


def router(order, observed, budget, pairing):
    workers = [set(seq[:budget]) for seq in observed]
    final = set()
    records = sum(map(len, workers))
    for left, right in PAIRS[pairing]:
        sources = workers[left] | workers[right]
        packet = [e for e in order if e in sources][:budget]
        records += len(packet)
        final.update(packet)
    return final, 6 * 4 + records * 4


def connected(open_edges):
    parent = list(range(SIDE * SIDE))
    def root(vertex):
        while parent[vertex] != vertex:
            parent[vertex] = parent[parent[vertex]]
            vertex = parent[vertex]
        return vertex
    for i in open_edges:
        u, v = EDGES[i]
        parent[root(u)] = root(v)
    return root(0) == root(SIDE * SIDE - 1)


def opened(bits):
    require(len(bits) == len(EDGES) and set(bits) <= {"0", "1"}, "Invalid edge vector")
    return {i for i, value in enumerate(bits) if value == "1"}


def decide(in_view, open_edges):
    if connected(in_view & open_edges):
        return "YES"
    # Giving every missing edge the open state bounds possible connectivity from above.
    if not connected(ALL_EDGES - (in_view - open_edges)):
        return "NO"
    return "UNKNOWN"


ALL_EDGES = set(range(len(EDGES)))


def score(answer, gold):
    if answer == "UNKNOWN":
        return "unknown"
    return "correct" if (answer == "YES") == gold else "wrong"


def exact_panel():
    reference = {r["board"]: r for r in rows("01_exact_worlds.csv")}
    checked_ids = set()
    counts = Counter()
    for r in rows("replay_inputs/exact_edges.csv"):
        name = r["world"]
        require(name not in checked_ids, name)
        checked_ids.add(name)
        opened_edges = opened(r["oracle"])
        gold = connected(opened_edges)
        ranked = ranked_edges(r["seed"], "geometric")
        obs = observations(ranked)
        for pairing in ("horizontal", "diagonal"):
            retained, size = router(ranked, obs, 40, pairing)
            answer = decide(retained, opened_edges)
            require(answer == reference[name][pairing] and size == 856, (name, pairing))
            require(score(answer, gold) != "wrong", name)
            counts[pairing] += answer != "UNKNOWN"
    require(checked_ids == set(reference) and len(checked_ids) == 384, "Exact worlds")
    print(f"Exact observations. Horizontal {counts['horizontal']}/384, diagonal {counts['diagonal']}/384.")


def semantic_panel():
    reference = {r["world"]: r for r in rows("02_semantic_worlds.csv")}
    aggregates = {(r["model"], r["policy"], int(r["budget"]), r["pairing"]): r
                  for r in rows("03_readout_conditions.csv")}
    counts = Counter()
    checked_ids = set()
    for r in rows("replay_inputs/semantic_edges.csv"):
        name = r["world"]
        require(name not in checked_ids, name)
        checked_ids.add(name)
        opened_by_model = {model: opened(r[model]) for model in MODELS}
        gold = connected(opened_by_model["oracle"])
        require(gold == (reference[name]["gold_connected"] == "True"), name)
        for policy in ("geometric", "hash"):
            ranked = ranked_edges(r["seed"], policy)
            obs = observations(ranked)
            for budget in BUDGETS:
                for pairing in PAIRS:
                    retained, size = router(ranked, obs, budget, pairing)
                    for model in MODELS:
                        status = score(decide(retained, opened_by_model[model]), gold)
                        key = (model, policy, budget, pairing)
                        require(size == int(aggregates[key]["serialized_bytes"]), (name, key))
                        counts[key, status] += 1
                        if (policy, budget, pairing) == ("geometric", 40, "horizontal"):
                            require(status == reference[name][model], (name, model))
    require(checked_ids == set(reference) and len(checked_ids) == 512, "Semantic worlds")
    require(len(aggregates) == 144, "Condition count")
    for key, expected in aggregates.items():
        for status in ("correct", "wrong", "unknown"):
            require(counts[key, status] == int(expected[status]), (key, status))
    values = [counts[(m,"geometric",40,"horizontal"),"correct"] for m in ("clm","linear","logistic")]
    print(f"Semantic worlds. CLM {values[0]}/512, original linear {values[1]}/512, optimized logistic {values[2]}/512.")
    print("Verified all 144 combinations of readout, priority, packet budget and pairing.")


def repeated_training_and_games():
    seeds = rows("04_training_seeds.csv")
    require(len(seeds) == 10 and len({r["seed"] for r in seeds}) == 10, "Seed count")
    for r in seeds:
        both, clm, linear, neither = (int(r[k]) for k in ("both_correct","clm_only","linear_only","neither"))
        require(both + clm + linear + neither == 512, r["seed"])
        require(both + clm == int(r["clm_correct"]) and both + linear == int(r["linear_correct"]), r["seed"])
    clm, linear = [mean(int(r[k]) for r in seeds) for k in ("clm_correct","linear_correct")]
    comparisons = rows("05_paired_contrasts.csv")
    for r in comparisons:
        if r["panel"] == "repeated training":
            require(abs((clm-linear)*100/512 - float(r["difference_pp"])) < 1e-10, r["panel"])
    print(f"Training repeats. Mean CLM {clm:.1f}/512 and original linear {linear:.1f}/512 across ten paired seeds.")
    margins = {}
    for r in rows("08_game_margins.csv"):
        key = (r["method"], r["opponent"], int(r["board_index"]))
        require(key not in margins, key)
        margins[key] = float(r["margin_fish"])
    for r in rows("09_game_comparisons.csv"):
        contrast, opponent = r["comparison"].split("_vs_")
        first, second = contrast.split("_minus_")

        def margin(method, i):
            return 0 if method == "zero" else margins[(method,opponent,i)]
        n = int(r["boards"])
        difference = mean(margin(first, i)-margin(second,i) for i in range(1,n+1))
        require(abs(difference-float(r["mean_difference_fish"])) < 1e-10, r["comparison"])
    print("Verified all seven game point contrasts from board-level seat-swapped margins.")


def verify_files():
    for line in (ROOT / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        digest, filename = line.split("  ", 1)
        actual = hashlib.sha256((ROOT / filename).read_bytes()).hexdigest()
        require(actual == digest, filename)


if __name__ == "__main__":
    verify_files()
    exact_panel()
    semantic_panel()
    repeated_training_and_games()

