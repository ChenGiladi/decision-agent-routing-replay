# Rebuild the semantic predictions from source inputs

The cached analysis in [seed_scale](../seed_scale/README.md) starts from local predictions. This optional workflow starts from the source corpus and the frozen Qwen3-8B encoder. It reconstructs the original prompts, encodes the four panels, trains one of the ten paired seeds, and compares its assessment predictions with the published replay data.

## Input and environment

Use the exact [GLUE/MultiNLI revision](https://huggingface.co/datasets/nyu-mll/glue/tree/a3f3ab759b9d7018046ce361f115ef38276d2e1e), [Qwen3-8B revision](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218), and [pretrained CLM head revision](https://huggingface.co/Contrastive-LM/CLM-v0.1-8B/tree/e939398d4556fcd9400c76fa8c5a513202f42b0a), subject to the upstream terms. Obtain the encoder snapshot locally using the standard Hugging Face Hub download tools. The two CLM projection heads are contained in `CLM_v0.1-8B.pt`. The affine model needs only the encoder.

Run from the repository root. The local corpus check uses the Python standard library. Fetching the corpus additionally uses Hugging Face `datasets`. Encoding uses CUDA with NF4 support, PyTorch, NumPy, Transformers, Accelerate and bitsandbytes. Head fitting uses PyTorch and NumPy. The original run used Python 3.12.3, PyTorch 2.6.0+cu124, and Transformers 4.57.1. Detailed settings are in [provenance.json](../seed_scale/provenance.json). Keep the local corpus, encoder snapshot and generated cache outside the repository. The four FP32 input matrices require approximately 1.02 GiB in total, in addition to the corpus and model snapshot.

## Regeneration

1. Reconstruct all 66,560 prompts and compare their ordered digests with the experiment. To download the dataset once, run `python upstream/encode.py --corpus /path/to/corpus --fetch`. For a pre-existing local corpus, omit `--fetch`. The expected local files are `source_train.jsonl.gz` and `source_validation_matched.jsonl.gz`, with the original Hugging Face fields `idx`, `label`, `premise` and `hypothesis`. The program looks up the source ID in its declared split.

2. Regenerate the embeddings to a new local directory. Run `python upstream/encode.py --corpus /path/to/corpus --encoder-dir /path/to/qwen-snapshot --output /path/to/cache`. The encoder loads only local files, processes one input at a time, and stores L2-normalized last-token embeddings and labels. This is the expensive stage. The panel digests and original NumPy file fingerprints are in [reference.json](reference.json). Floating-point results can depend on the device and library versions.

3. Fit the two readouts for one paired seed. Use distinct output directories.

```text
python upstream/fit_heads.py --cache /path/to/cache --model linear --seed 310071 --output /path/to/linear-310071
python upstream/fit_heads.py --cache /path/to/cache --model clm --head /path/to/CLM_v0.1-8B.pt --seed 310071 --output /path/to/clm-310071
```

Repeat for seeds 310072 through 310080 to reconstruct all 20 fits. CUDA is the original training device. `--device cpu` also runs a fit. Predictions are computed on CPU in both modes. For each run, `report.json` records selected epoch, qualification accuracy and recalls, and the number of differences from the reference assessment predictions. Zero differences means all 57,344 edge classifications matched for that fit. `predictions.npz` retains the new binary predictions. The candidate-order check is algebraic, reversing the two precomputed candidate scores. A score tie maps to unsupported. To reproduce the recorded aggregate world results and confidence intervals from the supplied reference predictions, run `python seed_scale/replay_seed_scale.py --scope seed`.

## Verification

`python upstream/smoke.py` fits both readouts to synthetic inputs on CPU and compares independent evaluation paths without fetching any material. In a separate check against the original local data, all 66,560 ordered prompts matched. A complete affine refit from cached embeddings for seed 310071 selected epoch 20, reached 88.671875% qualification accuracy and matched all 57,344 original assessment predictions. This check used PyTorch 2.13.0+cu126 on CPU. For the same seed, the portable CLM scorer loaded the previously fitted checkpoint and reproduced all 512 original qualification classifications. The full four-panel Qwen encoding and all 20 fresh fits were outside these checks. The cached scale experiment uses a separately fitted optimized logistic readout. Its replay and settings are in [seed_scale](../seed_scale/README.md).

[Reference digests](reference.json) identify the original input prompts, source scripts and historical NumPy embeddings. Each ordered prompt digest is SHA-256 over the concatenation of the 32-byte SHA-256 digests of each exact UTF-8 prompt in panel order.

