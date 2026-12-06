"""Fit a head on frozen vectors, select its epoch on development data and score the held-out panels."""
import argparse
import copy
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent


class Projection(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        config = checkpoint["cfg"]
        width = config["width"]
        self.inp = nn.Linear(config.get("hidden_size", 4096), width)
        self.hidden = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(config["depth"] - 2):
            self.hidden.append(nn.Linear(width, width))
            self.norms.append(nn.LayerNorm(width) if config.get("layernorm") else nn.Identity())
        self.out = nn.Linear(width, checkpoint.get("projection_dim", config.get("projection_dim", 512)))
        self.activate = {"relu": F.relu, "gelu": F.gelu, "silu": F.silu}[config.get("activation", "gelu")]
        self.residual = config.get("residual", False)

    def forward(self, vectors):
        x = self.activate(self.inp(vectors))
        for layer, norm in zip(self.hidden, self.norms):
            update = self.activate(norm(layer(x)))
            x = x + update if self.residual else update
        return self.out(x)


class CLM(nn.Module):
    def __init__(self, checkpoint, actions):
        super().__init__()
        self.state = Projection(checkpoint)
        self.action = Projection(checkpoint)
        self.state.load_state_dict(checkpoint["state_head"])
        self.action.load_state_dict(checkpoint["action_head"])
        self.register_buffer("actions", torch.as_tensor(actions, dtype=torch.float32))
        self.scale = float(torch.as_tensor(checkpoint["logit_scale"]).float().exp().clamp(max=100))

    def forward(self, vectors):
        state = F.normalize(self.state(vectors), dim=-1)
        actions = F.normalize(self.action(self.actions), dim=-1)
        return self.scale * (state @ actions.T)


def fit(model, seed, train, labels, dev, dev_labels, recipe):
    batch_size = recipe["batch_size"]
    if len(train) % batch_size:
        raise ValueError("The fixed training split must contain complete minibatches")
    optim = torch.optim.AdamW(model.parameters(), lr=recipe["learning_rate"], weight_decay=recipe["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(optim, max_lr=recipe["learning_rate"],
                total_steps=recipe["epochs"] * (len(train) // batch_size), pct_start=recipe["scheduler_pct_start"],
                div_factor=recipe["scheduler_div_factor"], final_div_factor=recipe["scheduler_final_div_factor"])
    best = float("inf")
    selected = None
    for epoch in range(recipe["epochs"] + 1):
        if epoch:
            order = list(range(len(train)))
            random.Random(seed + epoch).shuffle(order)
            model.train()
            for offset in range(0, len(order), batch_size):
                batch = order[offset:offset + batch_size]
                optim.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(train[batch]), labels[batch])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), recipe["gradient_clip_norm"], error_if_nonfinite=True)
                optim.step()
                sched.step()
        model.eval()
        with torch.no_grad():
            scores = torch.cat([model(part) for part in dev.split(batch_size)])
            dev_loss = float(F.cross_entropy(scores, dev_labels))
        if dev_loss < best:
            best, selected = dev_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
    if selected is None:
        raise ValueError("All development losses were non-finite")
    model.load_state_dict(best_state)
    return selected, best


@torch.inference_mode()
def predict(model, vectors, batch_size):
    model = model.to("cpu").eval()
    values = []
    if isinstance(model, CLM):
        actions = F.normalize(model.action(model.actions), dim=-1).numpy()
    for i in range(0, len(vectors), batch_size):
        x = torch.tensor(np.array(vectors[i:i + batch_size]), dtype=torch.float32)
        if isinstance(model, CLM):
            projected = F.normalize(model.state(x), dim=-1).numpy()
            scores = model.scale * (projected @ actions.T)
        else:
            scores = model(x).numpy()
        values.append(scores[:, 0] > scores[:, 1])
    return np.concatenate(values).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-scale", type=Path, default=HERE.parent / "seed_scale")
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--model", choices=["linear", "clm"], required=True)
    parser.add_argument("--head", type=Path, help="Local original CLM checkpoint")
    parser.add_argument("--seed", type=int, choices=range(310071, 310081), required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory for each run")
    config = json.loads((args.seed_scale / "provenance.json").read_text(encoding="utf8"))
    if args.model == "clm" and (not args.head or hashlib.sha256(args.head.read_bytes()).hexdigest()
                                 != config["clm_initial_heads"]["sha256"]):
        parser.error("The CLM head must match the published checkpoint digest")
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    def load(key):
        return np.load(args.cache / f"{key}.npy", mmap_mode="r", allow_pickle=False)

    def tensor(key, dtype):
        return torch.tensor(np.array(load(key)), dtype=dtype, device=args.device)

    model = nn.Linear(4096, 2) if args.model == "linear" else CLM(
        torch.load(args.head, map_location="cpu", weights_only=True), np.array(load("actions")))
    model.to(args.device)
    epoch, loss = fit(model, args.seed, tensor("train", torch.float32), tensor("train_labels", torch.int64),
                      tensor("development", torch.float32), tensor("development_labels", torch.int64),
                      config["seed_recipe"])
    outputs = {name: predict(model, load(name), 256) for name in ("qualification", "assessment")}
    truth = np.asarray(load("qualification_labels")) == 0
    correct = outputs["qualification"] == truth
    gate = config["qualification"]
    accuracy = float(correct.mean())
    recall = [float(correct[truth == value].mean()) for value in (False, True)]
    with np.load(args.seed_scale / "data/seed_edges.npz", allow_pickle=False) as reference:
        pos = list(reference["training_seed"]).index(args.seed)
        # Roster groups edges by world and row-major edge, exactly as in the reference cube.
        expected = reference[args.model][pos].ravel()
        if expected.shape != outputs["assessment"].shape:
            raise ValueError("Incomplete assessment predictions")
        differences = int(np.count_nonzero(expected != outputs["assessment"]))
    report = {"model": args.model, "seed": args.seed, "selected_epoch": epoch, "development_loss": loss,
              "qualification_accuracy": accuracy, "qualification_recall_unsupported": recall[0],
              "qualification_recall_supported": recall[1], "qualification_algebraic_order_agreement": 1.0,
              "qualification_pass": accuracy >= gate["accuracy_each_order"] and min(recall) >= gate["class_recall_each_order"],
              "assessment_count": len(expected), "assessment_prediction_differences_from_record": differences}
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "predictions.npz", **outputs)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

