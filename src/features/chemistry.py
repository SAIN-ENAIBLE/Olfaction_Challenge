"""
chemistry.py

Based on `chemistry.py` by Lee et al. for https://github.com/osmoai/publications

Contains similarities for molecular fingerprints/embeddings.
"""

from collections.abc import Iterator

import numpy as np
from rdkit.Chem import Mol


def tanimoto_sim(molecule_1: Mol, molecule_2: Mol) -> float:
    ...

def bulk_similarity() -> Iterator[np.ndarray]:
    ...