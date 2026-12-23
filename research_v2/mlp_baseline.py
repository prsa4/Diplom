import copy
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from chemistry import DESCRIPTORS
from data_pipeline import PARTS, PROCESSED, ROOT
from training import conformal_radius, evaluate, preprocessor

OUTPUT = ROOT / "experiments/mlp_baseline"
WEIGHTS = ROOT / "weights/mlp_baseline"
SETTINGS = dict(widths=[128, 64], dropout=.15, lr=.001, weight_decay=.0001,
                batch_size=128, max_epochs=55, patience=10)


def network():
    first, second = SETTINGS["widths"]
    return nn.Sequential(nn.Linear(len(DESCRIPTORS), first), nn.ReLU(), nn.Dropout(SETTINGS["dropout"]),
                         nn.Linear(first, second), nn.ReLU(), nn.Linear(second, 1), nn.Flatten(0, 1))


@torch.inference_mode()
def predict(model, x):
    model.eval()
    return model(x).numpy()


def run(table, method, seed):
    source = ROOT / "weights/aqsoldb" / method / str(seed)
    manifest_path = source / "split.csv"
    manifest = pd.read_csv(manifest_path)
    if not manifest.canonical.is_unique or set(manifest.partition) != set(PARTS):
        raise ValueError(f"Invalid manifest {manifest_path}")
    parts = {p: table.loc[manifest.loc[manifest.partition.eq(p), "canonical"]] for p in PARTS}
    fit = parts["train"]
    scaler = preprocessor(scale=True).fit(fit[list(DESCRIPTORS)].to_numpy())
    inputs = {p: torch.from_numpy(scaler.transform(frame[list(DESCRIPTORS)].to_numpy()).astype("float32"))
              for p, frame in parts.items()}
    torch.manual_seed(seed)
    loader = DataLoader(TensorDataset(inputs["train"], torch.tensor(fit.logS.to_numpy(), dtype=torch.float32)),
                        batch_size=SETTINGS["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    model = network()
    optimizer = torch.optim.AdamW(model.parameters(), lr=SETTINGS["lr"], weight_decay=SETTINGS["weight_decay"])
    history = []
    best_loss, best_epoch, best_weights = float("inf"), 0, None
    for epoch in range(1, SETTINGS["max_epochs"] + 1):
        model.train()
        for x_batch, y_batch in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(x_batch), y_batch)
            loss.backward()
            optimizer.step()
        train = predict(model, inputs["train"])
        val = predict(model, inputs["validation"])
        val_loss = evaluate(parts["validation"].logS, val)["rmse"]
        history.append(dict(epoch=epoch, train_rmse=evaluate(fit.logS, train)["rmse"], validation_rmse=val_loss))
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_weights = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= SETTINGS["patience"]:
            break
    if best_weights is None:
        raise RuntimeError("No valid MLP checkpoint.")
    model.load_state_dict(best_weights)
    calibrated = predict(model, inputs["calibration"])
    radius = conformal_radius(abs(calibrated - parts["calibration"].logS.to_numpy()), .1)
    test = parts["test"]
    actual = test.logS.to_numpy()
    test_predictions = predict(model, inputs["test"])
    outputs = {}
    for name in ("CatBoost", "LightGBM", "GNN", "Hybrid"):
        reference = pd.read_csv(source / f"{name}_predictions.csv")
        if reference.canonical.tolist() != test.index.tolist() or not np.allclose(reference.actual, actual):
            raise ValueError(f"Existing {name} rows do not match {manifest_path}")
        outputs[name] = reference.predicted.to_numpy()
    result = pd.DataFrame(dict(canonical=test.index, actual=actual, MLP=test_predictions, **outputs))
    directory = WEIGHTS / method / str(seed)
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(best_weights, directory / "MLP.pt")
    joblib.dump(scaler, directory / "transform.joblib")
    result.to_csv(OUTPUT / f"{method}_{seed}_predictions.csv", index=False)
    pd.DataFrame(history).to_csv(OUTPUT / f"{method}_{seed}_history.csv", index=False)
    print(f"{method}/{seed}: best epoch {best_epoch}, validation RMSE {best_loss:.4f}", flush=True)
    return [
        dict(split=method, seed=seed, model=name, n=len(actual), **evaluate(actual, result[name]),
             best_epoch=best_epoch if name == "MLP" else None,
             validation_rmse=best_loss if name == "MLP" else None,
             coverage=np.mean(abs(actual - test_predictions) <= radius) if name == "MLP" else None,
             radius=radius if name == "MLP" else None)
        for name in ("MLP", *outputs)
    ]


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source = PROCESSED / "aqsoldb.csv"
    table = pd.read_csv(source).set_index("canonical")
    if not table.index.is_unique:
        raise ValueError(f"Duplicate structures in {source}")
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    results = [row for method in config["splits"] for seed in config["seeds"] for row in run(table, method, seed)]
    pd.DataFrame(results).to_csv(OUTPUT / "metrics.csv", index=False)
    (OUTPUT / "protocol.json").write_text(json.dumps({
        "settings": SETTINGS, "seeds": config["seeds"], "splits": config["splits"], "device": "CPU",
        "torch": torch.__version__, "descriptors": list(DESCRIPTORS),
        "data_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
