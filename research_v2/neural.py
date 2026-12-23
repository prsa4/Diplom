import json
import logging
import os
import random

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, global_add_pool, global_mean_pool
from torch_geometric.utils.smiles import x_map, e_map

from chemistry import DESCRIPTORS, parse

LOG = logging.getLogger(__name__)
CIP = {"R": 1, "S": 2, "r": 3, "s": 4}
ATOM_SIZES = [len(values) + 1 for values in x_map.values()] + [6]
BOND_SIZES = [len(values) + 1 for values in e_map.values()] + [2]


def graph(mol):
    from rdkit import Chem
    mol = parse(Chem.MolToSmiles(mol))
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    atoms = []
    for atom in mol.GetAtoms():
        values = (atom.GetAtomicNum(), str(atom.GetChiralTag()), atom.GetTotalDegree(),
                  atom.GetFormalCharge(), atom.GetTotalNumHs(), atom.GetNumRadicalElectrons(),
                  str(atom.GetHybridization()), atom.GetIsAromatic(), atom.IsInRing())
        atoms.append([
            vocab.index(value) if value in vocab else len(vocab)
            for value, vocab in zip(values, x_map.values())
        ] + [CIP.get(atom.GetProp("_CIPCode"), 5) if atom.HasProp("_CIPCode") else 0])
    from torch_geometric.data import Data
    edges, features = [], []
    for bond in mol.GetBonds():
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        values = (str(bond.GetBondType()), str(bond.GetStereo()), bond.GetIsConjugated())
        category = [
            vocab.index(value) if value in vocab else len(vocab)
            for value, vocab in zip(values, e_map.values())
        ] + [int(bond.GetIsAromatic())]
        edges.extend([(begin, end), (end, begin)])
        features.extend([category, category])
    return Data(x=torch.tensor(atoms, dtype=torch.long),
                edge_index=torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T.contiguous(),
                edge_attr=torch.tensor(features, dtype=torch.long).reshape(-1, len(BOND_SIZES)))


class CategoricalEncoder(nn.Module):
    def __init__(self, sizes, hidden):
        super().__init__()
        self.embeddings = nn.ModuleList(nn.Embedding(size, hidden) for size in sizes)

    def forward(self, values):
        return sum(layer(values[:, i]) for i, layer in enumerate(self.embeddings))


class SolubilityNetwork(nn.Module):
    def __init__(self, hidden, layers, dropout, hybrid):
        super().__init__()
        self.atoms = CategoricalEncoder(ATOM_SIZES, hidden)
        self.bonds = CategoricalEncoder(BOND_SIZES, hidden)
        self.layers = nn.ModuleList(
            GINEConv(nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(),
                                   nn.Linear(hidden, hidden)), train_eps=True)
            for _ in range(layers)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.dropout = nn.Dropout(dropout)
        self.descriptor_encoder = (
            nn.Sequential(nn.Linear(len(DESCRIPTORS), hidden), nn.LayerNorm(hidden), nn.SiLU())
            if hybrid else None
        )
        self.readout = nn.Sequential(nn.Linear(hidden * (3 if hybrid else 2), hidden),
                                     nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, data):
        x = self.atoms(data.x)
        edges = self.bonds(data.edge_attr)
        for layer, norm in zip(self.layers, self.norms):
            x = x + self.dropout(torch.nn.functional.silu(norm(layer(x, data.edge_index, edges))))
        branches = [global_mean_pool(x, data.batch), global_add_pool(x, data.batch)]
        if self.descriptor_encoder is not None:
            branches.append(self.descriptor_encoder(data.desc))
        return self.readout(torch.cat(branches, dim=-1)).flatten()


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    return torch.cat([model(batch.to(device)).cpu() for batch in loader]).numpy()


def atomic_save(state, path):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def train_neural(name, table, part, config, seed, directory, resume, signature):
    from training import preprocessor
    settings = config["neural"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(config["threads"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    hybrid = name == "Hybrid"
    arch = {key: settings[key] for key in ("hidden", "layers", "dropout")} | {"hybrid": hybrid}
    model = SolubilityNetwork(**arch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    transform = None
    if hybrid:
        x = table[list(DESCRIPTORS)].to_numpy()
        transform = preprocessor(scale=True)
        transform.fit(x[part["train"]])
        x = transform.transform(x).astype(np.float32)
        joblib.dump(transform, directory / f"{name}_transform.joblib")
    dataset = []
    for i, row in enumerate(table.itertuples()):
        data = graph(parse(row.canonical))
        data.y = torch.tensor([row.logS], dtype=torch.float32)
        if hybrid:
            data.desc = torch.from_numpy(x[i:i + 1])
        dataset.append(data)

    def loader(split_name, epoch=None):
        generator = torch.Generator().manual_seed(seed + (epoch or 0))
        return DataLoader([dataset[i] for i in part[split_name]], settings["batch_size"],
                          shuffle=epoch is not None, generator=generator)

    latest = directory / f"{name}_latest.pt"
    best_path = directory / f"{name}.pt"
    best, stale, start, history = float("inf"), 0, 0, []
    if resume and latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["signature"] != signature or state["device"] != device.type:
            raise ValueError("Конфигурация, данные или устройство изменились с момента checkpoint.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        best, stale, start, history = state["best"], state["stale"], state["epoch"] + 1, state["history"]
        atomic_save({"model": state["best_model"], "architecture": arch}, best_path)
    actual = table.logS.to_numpy()
    for epoch in range(start, settings["epochs"]):
        if stale >= settings["patience"]:
            break
        model.train()
        total = torch.zeros((), device=device)
        for batch in loader("train", epoch):
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(batch), batch.y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += loss.detach() * batch.num_graphs
        val = predict(model, loader("validation"), device)
        rmse = float(np.sqrt(np.mean((val - actual[part["validation"]]) ** 2)))
        if not np.isfinite(rmse):
            raise ArithmeticError("Обучение вернуло неконечную ошибку.")
        history.append({"epoch": epoch + 1, "train_rmse": float((total / len(part["train"])).sqrt()),
                        "validation_rmse": rmse})
        if rmse < best:
            best, stale = rmse, 0
            atomic_save({"model": model.state_dict(), "architecture": arch}, best_path)
        else:
            stale += 1
        best_state = torch.load(best_path, map_location="cpu", weights_only=True)["model"]
        atomic_save({"signature": signature, "device": device.type, "model": model.state_dict(),
                     "best_model": best_state, "optimizer": optimizer.state_dict(), "epoch": epoch,
                     "best": best, "stale": stale, "history": history, "cpu_rng": torch.get_rng_state(),
                     "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None}, latest)
        if epoch % 5 == 0 or stale >= settings["patience"]:
            LOG.info("%s %s epoch %d, val RMSE %.4f", name, device, epoch + 1, rmse)
    pd.DataFrame(history).to_csv(directory / f"{name}_history.csv", index=False)
    (directory / f"{name}_device.json").write_text(json.dumps({
        "device": torch.cuda.get_device_name() if device.type == "cuda" else device.type,
        "torch": torch.__version__, "epochs": len(history), "best_validation_rmse": best,
    }), encoding="utf-8")
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True)["model"])
    return tuple(predict(model, loader(p), device) for p in ("validation", "calibration", "test"))
