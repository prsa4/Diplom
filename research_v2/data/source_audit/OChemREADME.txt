- OChem.csv : Raw file obtained from OChem.

index: A numerical identifier for each entry in the dataset.
SMILES: Simplified Molecular Input Line Entry System.
CASRN: Chemical Abstracts Service Registry Number.
EXTERNALID: An external identifier that links to other databases or references.
N: Identifier specific to the dataset.
NAME: The name of the chemical compound.
ARTICLEID: Identifier for the article or publication where the data was reported.
PUBMEDID: Identifier for the article in the PubMed database, which indexes biomedical and life sciences literature.
PAGE: Page number in the publication where the data can be found.
TABLE: Table number in the publication where the data can be found.
Water solubility: The solubility of the chemical compound in water.
UNIT {Water solubility}: The unit of measurement for water solubility (e.g., mg/L, mol/L).
Water solubility {measured, converted}: Water solubility data, indicating whether the value is measured directly or converted from another unit.
UNIT {Water solubility}.1: The unit of measurement for the converted water solubility value.
Dataset: The specific dataset or source from which the data is derived.
Temperature: The temperature at which the water solubility measurement was taken.
UNIT {Temperature}: The unit of measurement for temperature (e.g., Celsius, Kelvin).
Ionic strength: The ionic strength of the solution in which solubility was measured.
UNIT {Ionic strength}: The unit of measurement for ionic strength (e.g., mol/L).
comment (chemical): Additional comments or notes about the chemical compound.
source: The source from which the data was obtained.
pH: The pH value of the solution in which solubility was measured.
UNIT {pH}: The unit for pH, which is dimensionless.
Quality code: A code indicating the quality or reliability of the data.
UNIT {Quality code}: The unit or scale used for the quality code.
MW: Molecular weight of the chemical compound.
LogS (Format): Logarithm of the solubility.
Temperature (Format): Temperature format.
Temperature Keep (Format): Indicates whether the row is to be kept based on the temperature.
NB Hetero (Format): Number of heteroatoms in the chemical compound.
CpId: Compound identifier, a unique ID assigned to each chemical compound in the dataset.

- OChem_StandardizedStructures.csv
CpId: Compound identifier, a unique ID assigned to each chemical compound in the dataset.
SMILES: Standardized Simplified Molecular Input Line Entry System.

- OChem_Predicted.csv
smiles: Standardized Simplified Molecular Input Line Entry System.
log Solubility: Prediction of water solubility on the OChem dataset.

- AqSolDBc_Overlap.csv: AqSolDBc entries.
CpId: Original AqSolDB compound identifier, a unique ID assigned to each chemical compound in the dataset.
SMILES: Simplified Molecular Input Line Entry System.
LogS: Water solubility.
Pass_ChargeRatioPy: Most represented charged structure at pH of 7.0?

- OChem_Clean.csv : Curated version of OChem, with overlap annotation to AqSolDBc. (Ready for modeling)
SMILES: Simplified Molecular Input Line Entry System.
LogS (Format): OChem experimental solubility.
SD: Standard deviation of the experimental solubility assigned to the SMILES.
Reference: Origin of the data.
Overlapping: Does the compound overlap 'Overlap' or not 'New' with AqSolDBc.

