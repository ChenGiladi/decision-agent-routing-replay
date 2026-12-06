"""Reconstruct the original ordered model inputs and optionally run the frozen encoder."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rows_for(archive, roster, split, config):
    wanted = [row for row in roster if row["panel"] == split]
    lookup = {}
    for subset in sorted({row["mnli_split"] for row in wanted}):
        ids = {int(row["mnli_index"]) for row in wanted if row["mnli_split"] == subset}
        with gzip.open(archive / f"source_{subset}.jsonl.gz", "rt", encoding="utf8") as source:
            for line in source:
                item = json.loads(line)
                idx = int(item["idx"])
                if idx in ids:
                    if (subset, idx) in lookup:
                        raise ValueError("Duplicate source index")
                    lookup[subset, idx] = item
    for index, row in enumerate(wanted):
        item = lookup[row["mnli_split"], int(row["mnli_index"])]
        label = int(item["label"])
        if int(row["row"]) != index or label != int(row["three_way_label"]):
            raise ValueError(f"Source or label mismatch in {split} row {index}")
        text = config["state_template"].format(passage=item["premise"], claim=item["hypothesis"],
                                                instruction=config["instruction"])
        yield text, int(label != 0)


def fetch(config, destination):
    from datasets import load_dataset
    db = config["dataset"]
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("train", "validation_matched"):
        path = destination / f"source_{name}.jsonl.gz"
        if path.exists():
            continue
        split = load_dataset(db["name"], db["configuration"], revision=db["revision"], split=name)
        temporary = path.with_suffix(".partial")
        with gzip.open(temporary, "wt", encoding="utf8") as out:
            for item in split:
                out.write(json.dumps({k: item[k] for k in ("idx", "label", "premise", "hypothesis")}) + "\n")
        temporary.replace(path)


def frozen_encoder(model_path):
    import torch
    from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    opts = {"local_files_only": True, "trust_remote_code": False}
    tok = AutoTokenizer.from_pretrained(model_path, **opts)
    net = AutoModel.from_pretrained(model_path, quantization_config=quant, torch_dtype=torch.float16,
                                    device_map={"": 0}, attn_implementation="sdpa", low_cpu_mem_usage=True,
                                    **opts).eval()

    @torch.inference_mode()
    def embed(text):
        inputs = tok(text, add_special_tokens=False, truncation=False, return_tensors="pt").to("cuda")
        hidden = net(**inputs, use_cache=False, return_dict=True).last_hidden_state
        last = int(inputs.attention_mask[0].sum()) - 1
        return torch.nn.functional.normalize(hidden[0, last].float(), dim=0).cpu().numpy()
    return embed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-scale", type=Path, default=HERE.parent / "seed_scale")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true", help="Obtain the pinned dataset from Hugging Face")
    parser.add_argument("--encoder-dir", type=Path, help="Local pinned Qwen3-8B snapshot")
    parser.add_argument("--output", type=Path, help="Local directory for embeddings and gold labels")
    args = parser.parse_args()
    if bool(args.encoder_dir) != bool(args.output):
        parser.error("Pass both --encoder-dir and --output for encoding")
    config = json.loads((args.seed_scale / "provenance.json").read_text(encoding="utf8"))
    if args.fetch:
        fetch(config, args.corpus)
    with gzip.open(args.seed_scale / "data/split_indices.csv.gz", "rt", encoding="utf8") as f:
        roster = list(csv.DictReader(f))
    reference = json.loads((HERE / "reference.json").read_text(encoding="utf8"))
    if args.output:
        import numpy as np
        os.environ["HF_HUB_OFFLINE"] = "1"
        embed = frozen_encoder(args.encoder_dir)
        args.output.mkdir(parents=True, exist_ok=False)
        actions = [config["candidates"][key] for key in ("supported", "unsupported")]
        np.save(args.output / "actions.npy", np.stack([embed(text) for text in actions]))
    for split, size in config["dataset"]["split_sizes"].items():
        digest = hashlib.sha256()
        if args.output:
            dest = args.output / f"{split}.npy"
            temp = dest.with_suffix(".partial")
            array = np.lib.format.open_memmap(temp, mode="w+", dtype="<f4", shape=(size, 4096))
            labels = []
        count = 0
        for index, (text, label) in enumerate(rows_for(args.corpus, roster, split, config)):
            digest.update(hashlib.sha256(text.encode("utf8")).digest())
            if args.output:
                array[index] = embed(text)
                labels.append(label)
            count += 1
        if count != size or digest.hexdigest() != reference["ordered_prompt_sha256"][split]:
            raise ValueError(f"Original input prompts did not match for {split}")
        if args.output:
            array.flush()
            del array
            temp.replace(dest)
            np.save(args.output / f"{split}_labels.npy", np.asarray(labels, dtype=np.int64))
        print(f"{split}: matched all {count} reference prompts")


if __name__ == "__main__":
    main()

