# Communication and Information Selection in Networks of Decision Agents

The original software in this repository is available under the [MIT License](LICENSE). External datasets, pretrained weights and dependencies retain their respective licenses. The software license covers the original code and its documentation. Research data and the manuscript are separate materials.

## Reproduce the results

Use Python 3.11–3.13 on a CPU. In an activated virtual environment, run these commands from the extracted archive or repository root. Once NumPy is installed the analyses run offline.

```sh
python -m pip install -r requirements.txt
python run_all.py
```

At 856 internal bytes per world, geometric selection resolves 327 of 384 horizontal cases and 192 diagonal cases. Seeded hash selection resolves 79 horizontal cases and 63 diagonal cases. The paired horizontal-minus-diagonal differences are +35.16 percentage points (95% interval 30.21 to 40.10) and +4.17 points (2.08 to 6.25).

Across these same worlds, the exploratory difference between the two pairing effects is +30.99 points (95% paired stratified interval 25.78 to 36.20). The selection replay recomputes this interval using 20,000 resamples within the six probability and connectivity strata.

On the same 512 semantic test worlds, the adapted nonlinear readout correctly resolves 325 cases, the original linear readout 323 and the optimized logistic control 326. The ten paired training runs reuse the same test worlds.

| Command | What it reproduces |
| --- | --- |
| `python generate_exact_worlds.py` | Generates the 384 stratified exact worlds and checks all 43,008 edge states. |
| `python selection_replay.py` | Replays both selection rules across all three pairings and checks every exact case at 856 bytes. |
| `python pairing_strata.py` | Prints horizontal-only, diagonal-only, both-resolved and both-unresolved counts by edge probability and reference connectivity. |
| `python routing_controls.py` | Replays the exploratory direct star with 80 ranked unique facts, interleaved columns, unique-fact counts and byte totals on all 384 exact worlds. |
| `python replay.py` | Verifies checksums, recomputes the 144 fixed-readout conditions, and checks paired seed and game point estimates. |
| `python semantic_intervals.py` | Checks the paired contingency tables and confidence intervals of both fixed-checkpoint semantic comparisons. |
| `python sensitivity_replay.py` | Recomputes all 228 exact, drawing and photograph contrasts and their 20,000-resample paired intervals. |
| `python family_replay.py` | Replays the six graph shapes, two priorities and all 24 assignments on the archived exact, semantic and visual panels. |
| `python seed_scale/replay_seed_scale.py` | Recomputes ten paired training results and both uncertainty estimates. Recreates 24 large grids and routes archived reports through four graph families. |
| `python semantic_support/verify.py` | Recomputes fixed-checkpoint and repeated-seed differences in correct decisions whose retained evidence supports the answer. |

## Data and conventions

The ten numbered CSV files contain outcomes, comparisons and controls. TABLES.txt defines their units. Supplementary_results.pdf summarizes the results. The packet_records directory holds packet traces with retained edge identifiers, binary reports and Worker-source masks. Its manifest lists the panels and record counts. The seed_scale directory describes upstream inputs and data splits.

Each row of replay_inputs/exact_edges.csv or replay_inputs/semantic_edges.csv represents one 8 by 8 grid. Each 112-position binary string encodes the edges in row-major vertex order. Append the edge to the right, then the edge below each vertex wherever present. The oracle column gives the reference edge states. The semantic columns give local predictions. A YES decision requires a retained open path from the top left to the bottom right. A NO decision requires a retained separating cut. Otherwise the readout returns UNKNOWN.

The six-shape study uses 384 exact, 64 semantic, 96 drawing and 64 photograph worlds, with 40 facts per intermediate packet. In the outcomes table, a Worker mask of 1 means the first intermediate, 2 the second and 3 both. Equivalent assignments retain their multiplicity. The family contrast file gives the original stratified-bootstrap intervals. The family replay verifies the outcome totals.

The single-command replay starts the learned-observation experiments from recorded predictions. For model regeneration, [the optional upstream instructions](upstream/README.md) cover reconstructing the original 66,560 prompts, encoding with a locally available pinned Qwen3-8B snapshot and refitting the semantic heads. This path requires its own dependencies and model weights. Original image classification and fitting the board-game policy are separate experiments. The semantic observations derive from [MultiNLI](https://aclanthology.org/N18-1101/).
