"""Exploratory direct-star and region-assignment controls at 80 terminal inputs."""
from collections import Counter, defaultdict
from statistics import mean
from replay import EDGES, decide, observations, opened, ranked_edges, router, rows


def direct_packets(order, local_views):
    # Public ownership keeps a shared boundary fact in exactly one direct packet.
    allowed = set(order[:80])
    owned = set()
    packets = []
    for view in local_views:
        packet = [edge for edge in view if edge in allowed and edge not in owned]
        packets.append(packet)
        owned.update(packet)
    assert owned == allowed and sum(map(len, packets)) == 80
    return packets, owned


def main():
    resolved = Counter()
    unique = defaultdict(list)
    for world in rows("replay_inputs/exact_edges.csv"):
        for priority in ("geometric", "hash"):
            order = ranked_edges(world["seed"], priority)
            edges = opened(world["oracle"])
            original = observations(order)
            interleaved = [[e for e in order if region in {v % 8 % 4 for v in EDGES[e]}] for region in range(4)]
            packets, retained = direct_packets(order, original)
            assert len(packets) == 4 and sum(4 + 4*len(p) for p in packets) == 336
            resolved[priority, "rank-derived direct star"] += decide(retained, edges) != "UNKNOWN"
            for layout, views in (("quadrants", original), ("interleaved columns", interleaved)):
                for pairing in ("horizontal", "diagonal", "vertical"):
                    retained, payload = router(order, views, 40, pairing)
                    resolved[priority, layout, pairing] += decide(retained, edges) != "UNKNOWN"
                    unique[priority, layout, pairing, "unique facts"].append(len(retained))
                    unique[priority, layout, pairing, "bytes"].append(payload)
    for key, value in sorted(resolved.items()):
        print(", ".join(key), value, "/384")
    for key, values in sorted(unique.items()):
        print(", ".join(key), f"mean {mean(values):.3f}, range {min(values)} to {max(values)}")
    assert resolved["geometric", "rank-derived direct star"] == 338
    assert resolved["hash", "rank-derived direct star"] == 105
    assert [resolved["geometric", "interleaved columns", arm] for arm in ("horizontal", "diagonal")] == [281, 277]
    assert [resolved["hash", "interleaved columns", arm] for arm in ("horizontal", "diagonal")] == [55, 57]


if __name__ == "__main__":
    main()
