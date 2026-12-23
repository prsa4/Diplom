import numpy as np
import pandas as pd

from analog_ranking_extended import (
    BIGSOL, MODELS, filter_overlaps, rank_shortlist, select_pairs, tautomer_key, top5_evaluation,
)
from chemistry import fingerprint, parse


def test_tautomer_screen_holds_out_alternate_representation():
    ketone = tautomer_key("O=C1CCCCC1")
    enol = tautomer_key("OC1=CCCCC1")
    assert ketone == enol
    test = pd.DataFrame({"tautomer": [enol, tautomer_key("CCC")]})
    assert filter_overlaps(test, {"tautomer": {ketone}}).index.tolist() == [1]


def test_pair_matching_ignores_labels_and_uses_each_molecule_once():
    molecules = ["CCCCCCCC", "CCCCCCCCC", "CCCCCCCCCC", "CCCCCCCCCCC"]
    bits = {smiles: fingerprint(parse(smiles)) for smiles in molecules}
    measured = pd.DataFrame({"panel": "assay", "series": "method", "canonical": molecules,
                             "tautomer": molecules, "temperature_K": 298.15, "measured_logS": [1., 2., 3., 4.]})
    first = select_pairs(measured, bits)
    reordered = measured.assign(measured_logS=[4., 3., 2., 1.])
    pd.testing.assert_frame_equal(first, select_pairs(reordered, bits))
    assert len(first) == 2
    assert pd.concat([first.left_index, first.right_index]).is_unique


def test_fixed_shortlist_has_three_distinct_rankers():
    candidates = pd.DataFrame({"canonical": ["CCO", "CCCO", "CCCCO"], "measured_logS": [-3., -2., -1.]})
    estimates = pd.DataFrame({name: [1., 3., 2.] for name in MODELS}, index=candidates.canonical)
    choices = rank_shortlist(candidates, estimates)
    assert choices["Tanimoto"].tolist() == [0, 1, 2]
    assert choices["Known experimental"].tolist() == [2, 1, 0]
    assert choices["Hybrid"].tolist() == [1, 2, 0]


def test_top5_keeps_queries_with_no_compatible_candidates():
    one = pd.DataFrame({"panel": [BIGSOL], "series": ["doi A"], "source": ["doi A"],
                        "canonical": ["CCO"], "tautomer": ["CCO"], "measured_logS": [0.]})
    estimates = pd.DataFrame({name: [0.] for name in MODELS}, index=["CCO"])
    result = top5_evaluation(one, estimates, {"CCO": fingerprint(parse("CCO"))})
    assert result.shortlist_n.eq(0).all() and len(result) == len(MODELS) + 2
    assert not result.top1_hit_positive.any()
    assert np.isnan(result.top1_experimental_gain).all()
