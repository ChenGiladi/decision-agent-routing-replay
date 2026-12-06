"""Exercise affine and CLM fits without network access, a GPU or external weights."""
import numpy as np
import torch
from torch import nn
from fit_heads import CLM, Projection, fit, predict


def main():
    torch.set_num_threads(1)
    torch.manual_seed(23)
    generator = np.random.default_rng(23)
    x = torch.tensor(generator.normal(size=(48, 8)), dtype=torch.float32)
    y = (x[:, 1] > x[:, 0]).long()
    recipe = dict(epochs=4, batch_size=8, learning_rate=.005, weight_decay=0, gradient_clip_norm=1,
                  scheduler_pct_start=.1, scheduler_div_factor=25, scheduler_final_div_factor=10000)
    checkpoint = {"cfg": {"hidden_size": 8, "width": 12, "depth": 3, "residual": True, "layernorm": True},
                  "projection_dim": 4, "logit_scale": torch.tensor(1.)}
    checkpoint["state_head"] = Projection(checkpoint).state_dict()
    checkpoint["action_head"] = Projection(checkpoint).state_dict()
    for name, model in [("affine", nn.Linear(8, 2)), ("clm", CLM(checkpoint, x[:2].numpy()))]:
        epoch, loss = fit(model, 23, x[:32], y[:32], x[32:40], y[32:40], recipe)
        pred = predict(model, x[40:].numpy(), 3)
        with torch.inference_mode():
            scores = model(x[40:])
            expected = (scores[:, 0] > scores[:, 1]).numpy()
        if not 0 <= epoch <= 4 or not np.isfinite(loss) or not np.array_equal(pred, expected):
            raise RuntimeError("Failed CPU smoke test for " + name)
        print(f"{name}: selected epoch {epoch}; all eight held-out classifications matched.")


if __name__ == "__main__":
    main()

