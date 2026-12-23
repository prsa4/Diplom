import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.loader import DataLoader

from chemistry import DESCRIPTORS, descriptors, fingerprint, identity, parse, similarities
from conformer_pilot import strict_geometry_eligible
from data_pipeline import KEYS, PARTS, split
from external_validation import screen
from inference import CONSENSUS, Predictor
from neural import SolubilityNetwork, graph
from training import conformal_radius, evaluate


@pytest.mark.parametrize("smiles", ["", "nonsense", "CC invalid"])
def test_invalid_smiles(smiles):
    with pytest.raises(ValueError):
        parse(smiles)


def test_molecular_features_and_similarity():
    ethanol = parse("OCC")
    values = dict(zip(DESCRIPTORS, descriptors(ethanol)))
    assert values["MolWt"] == pytest.approx(46.069, abs=0.001)
    assert values["NumHDonors"] == values["NumHAcceptors"] == 1
    scores = similarities(fingerprint(ethanol), [fingerprint(parse(s)) for s in ("CCO", "c1ccccc1")])
    assert scores[0] == 1 and scores[1] < 1


def test_stereo_and_graph():
    left, right = [parse(f"F[C{stereo}H](Cl)Br") for stereo in ("@", "@@")]
    assert identity(left)[0] != identity(right)[0]
    assert identity(left)[1:] == identity(right)[1:]
    first, second = graph(left), graph(right)
    assert first.edge_index.shape == (2, 6)
    assert not torch.equal(first.x[:, -1], second.x[:, -1])
    assert graph(parse("[Na+]")).edge_attr.shape == (0, 4)
    batch = next(iter(DataLoader([first, second], batch_size=2)))
    model = SolubilityNetwork(hidden=8, layers=2, dropout=0.1, hybrid=False)
    prediction = model(batch)
    assert prediction.shape == (2,)
    prediction.sum().backward()
    assert model.atoms.embeddings[0].weight.grad is not None


def test_split_is_reproducible_without_structural_leakage():
    smiles = ["CCO", "CCCO", "c1ccccc1", "Oc1ccccc1", "c1ccncc1",
              "C1CCCCC1", "C1CCCC1", "C1COCCN1", "CC(=O)[O-].[Na+]", "CC(=O)O"] * 2
    table = pd.DataFrame([identity(parse(s)) for s in smiles], columns=KEYS)
    for method in ("random", "scaffold"):
        manifest = split(table, method, 42)
        pd.testing.assert_frame_equal(manifest, split(table, method, 42))
        assert set(manifest.partition) == set(PARTS)
        for key in KEYS if method == "scaffold" else KEYS[:-1]:
            assert manifest.groupby(key).partition.nunique().max() == 1


def test_finite_sample_calibration_and_metrics():
    assert conformal_radius(np.arange(1, 11), 0.2) == 9
    assert evaluate(np.arange(3), np.arange(3)) == {"mae": 0, "rmse": 0, "r2": 1}


def test_geometry_requires_identifiable_stereochemistry():
    assert strict_geometry_eligible("CC")
    assert strict_geometry_eligible("F[C@H](Cl)Br")
    assert strict_geometry_eligible("C/C=C/C")
    assert not strict_geometry_eligible("FC(Cl)Br")
    assert not strict_geometry_eligible("CC=CC")
    assert not strict_geometry_eligible("C[Zn]C")
    assert not torch.equal(graph(parse("C/C=C/C")).edge_attr, graph(parse(r"C/C=C\C")).edge_attr)


def test_external_screen_drops_matching_stereoisomers_and_ambiguous_duplicates():
    known = pd.DataFrame([identity(parse("F[C@H](Cl)Br"))], columns=KEYS)
    raw = pd.DataFrame({"SMILES": ["F[C@@H](Cl)Br", "OCC", "CCO", "CC(C)O"], "LogS": [1., 2., 3., 4.]})
    heldout, audit = screen(raw, {"reference": known})
    assert heldout.canonical.tolist() == ["CC(C)O"]
    assert audit["overlap_removed"] == 1
    assert audit["external_duplicate_rows_removed"] == 2


def test_consensus_combines_query_and_analogs_with_its_own_interval():
    predictor = Predictor.__new__(Predictor)
    predictor.catalog = pd.DataFrame({
        "canonical": ["CCO", "CCCO"], "logS": [-1., -2.], "source_id": ["one", "two"],
    })
    predictor.index = [fingerprint(parse(s)) for s in predictor.catalog.canonical]
    predictor.models = {
        "CatBoost": (lambda _: np.array([1., 2., 3.]), .1),
        "LightGBM": (lambda _: np.array([2., 3., 4.]), .2),
        "Hybrid": (lambda _: np.array([3., 4., 5.]), .3),
        "GNN": (lambda _: np.array([9., 9., 9.]), .4),
    }
    predictor.consensus_radius = .5
    _, estimates, analogs, _ = predictor.predict("CCO")
    assert estimates.iloc[0].to_dict() == {
        "model": CONSENSUS, "predicted_logS": 2., "lower_90": 1.5, "upper_90": 2.5,
    }
    assert analogs[f"{CONSENSUS}_predicted_logS"].tolist() == [3., 4.]
    assert analogs.experimental_logS.tolist() == [-1., -2.]
    predictor.consensus_radius = None
    assert CONSENSUS not in predictor.predict("CCO")[1].model.tolist()
