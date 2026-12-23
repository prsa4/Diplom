import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

DESCRIPTORS = (
    "MolWt", "MolLogP", "MolMR", "TPSA", "NumHDonors", "NumHAcceptors",
    "NumRotatableBonds", "RingCount", "FractionCSP3", "HeavyAtomCount",
    "NumHeteroatoms", "NumValenceElectrons", "NumAromaticRings",
    "NumAliphaticRings", "NumSaturatedRings", "NumAromaticHeterocycles",
    "NumAromaticCarbocycles", "NumAliphaticHeterocycles",
    "NumAliphaticCarbocycles", "LabuteASA", "BertzCT", "BalabanJ",
    "Chi0v", "Chi1v", "Chi2v", "Kappa1", "Kappa2", "Kappa3",
    "HallKierAlpha", "NOCount", "NHOHCount", "fr_Al_OH", "fr_Ar_OH",
    "fr_COO", "fr_ether", "fr_amide", "fr_ester", "fr_nitrile",
    "fr_NH0", "fr_NH1", "fr_NH2", "fr_halogen",
)
FUNCTIONS = [getattr(Descriptors, name) for name in DESCRIPTORS]
FINGERPRINT = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=2048, includeChirality=True
)
UNCHARGER = rdMolStandardize.Uncharger()
PARSER = Chem.SmilesParserParams()
PARSER.parseName = False


def parse(smiles):
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("Требуется непустая строка SMILES.")
    mol = Chem.MolFromSmiles(smiles.strip(), PARSER)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError("Некорректная структура SMILES.")
    return mol


def identity(mol):
    full = Chem.MolToSmiles(mol)
    connectivity = Chem.MolToSmiles(mol, isomericSmiles=False)
    parent = UNCHARGER.uncharge(rdMolStandardize.FragmentParent(mol))
    Chem.RemoveStereochemistry(parent)
    Chem.GetSymmSSSR(parent)
    parent_key = Chem.MolToSmiles(parent, isomericSmiles=False)

    inchi_key = Chem.MolToInchiKey(parent).split("-")[0]
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=parent)
    return full, connectivity, parent_key, inchi_key, scaffold


def descriptors(mol):
    values = np.empty(len(FUNCTIONS), dtype=float)
    for i, calculate in enumerate(FUNCTIONS):
        try:
            values[i] = calculate(mol)
        except (RuntimeError, ValueError, ZeroDivisionError, OverflowError):
            values[i] = np.nan
    values[~np.isfinite(values)] = np.nan
    return values


def fingerprint(mol):
    return FINGERPRINT.GetFingerprint(mol)


def similarities(query, index):
    return np.asarray(DataStructs.BulkTanimotoSimilarity(query, index))
