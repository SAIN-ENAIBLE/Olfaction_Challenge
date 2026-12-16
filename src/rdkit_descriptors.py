"""Calculate and preprocess RDKit's molecular descriptors."""

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, Mol
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


class RDKitDescriptors:
    def __init__(self) -> None:
        self.feature_names = tuple(name for name, _ in Descriptors.descList)

    def __call__(self, molecules: list[str | Mol]) -> np.ndarray:
        features = np.empty((len(molecules), len(self.feature_names)))
        for index, molecule in enumerate(molecules):
            mol = (
                Chem.MolFromSmiles(molecule) if isinstance(molecule, str) else molecule
            )
            if mol is None or mol.GetNumAtoms() == 0:
                raise ValueError(f"Invalid molecule at {index}: {molecule}.")
            values = Descriptors.CalcMolDescriptors(mol, missingVal=np.nan)
            features[index] = [values[name] for name in self.feature_names]

        features[~np.isfinite(features)] = np.nan
        return features


def fit_rdkit_preprocessor(train_features: np.ndarray) -> Pipeline:
    """Fit median imputation and standardization on training molecules only."""
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()
    ).fit(train_features)
