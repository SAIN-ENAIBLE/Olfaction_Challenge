"""
morgan_fingerprint.py

Morgan Fingerprint implementation using RDKit to instantiate embeddings based on SMILES 
found in the dataset.
"""

import numpy as np
from rdkit.Chem import Mol, MolFromSmiles, rdFingerprintGenerator


class MorganFingerprint:
    def __init__(self, radius: int = 2, n_bits: int = 2048, include_chirality: bool = True) -> None:
        if radius < 0:
            raise ValueError("Radius must be non-negative!")
        if n_bits <= 0:
            raise ValueError("n-bits must be positive!")

        self.radius = radius
        self.n_bits = n_bits
        self.include_chirality = include_chirality

        self.generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits, includeChirality=include_chirality)

    def __call__(self, molecules: list[str| Mol]) -> np.ndarray:
        fingerprints = []

        for idx, molecule in enumerate(molecules):
            if isinstance(molecule, str):
                mol = MolFromSmiles(molecule)
            elif isinstance(molecule, Mol):
                mol = molecule
            else:
                raise TypeError(f"Expected SMILES or RDKit Mol at index {idx}, "f"got {type(molecule).__name__}")

            if mol is None:
                raise ValueError(f"molecule value invalid at index {idx}")

            fingerprint = self.generator.GetFingerprintAsNumPy(mol)
            fingerprints.append(fingerprint)

        return np.stack(fingerprints).astype(np.float32)

if __name__ == "__main__":
    fingerprinter = MorganFingerprint()
    X = fingerprinter(["C", "CC", MolFromSmiles("CCC")])
    print(X.shape)  # (3, 2048)