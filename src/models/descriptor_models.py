"""
descriptor_models.py

Neural models for predicting odor descriptor intensities.
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class MoleculeDescriptor(nn.Module):
    """Score each molecule against all descriptors in target-column order."""

    def __init__(self, input_dim: int, n_labels: int, embedding_dim: int) -> None:
        super().__init__()
        self.molecule_encoder = nn.Sequential(
            nn.Linear(input_dim, embedding_dim),
            nn.ReLU()
        )
        self.descriptor_embeddings = nn.Embedding(n_labels, embedding_dim)
        nn.init.xavier_uniform_(self.descriptor_embeddings.weight)

    def encode_molecules(self, features: Tensor) -> Tensor:
        """Project fingerprints into the shared embedding space."""
        return self.molecule_encoder(features)

    def encode_descriptors(self, indices: Tensor | None = None) -> Tensor:
        """Return selected descriptor vectors, or all vectors in target-column order."""
        if indices is None:
            return self.descriptor_embeddings.weight
        return self.descriptor_embeddings(indices)

    def forward(self, features: Tensor) -> Tensor:
        """Predict standardized ratings by taking pairwise dot products."""
        return self.encode_molecules(features) @ self.encode_descriptors().T


class OrdinalMoleculeDescriptor(MoleculeDescriptor):
    """Predict ordered cumulative logits for the five intensity thresholds."""

    def __init__(self, input_dim: int, n_labels: int, embedding_dim: int) -> None:
        super().__init__(input_dim, n_labels, embedding_dim)
        self.first_threshold = nn.Parameter(torch.full((n_labels, 1), -2.0))
        self.threshold_gaps = nn.Parameter(torch.full((n_labels, 4), 0.5))

    def forward(self, features: Tensor) -> Tensor:
        scores = super().forward(features)
        gaps = F.softplus(self.threshold_gaps)
        thresholds = torch.cat((self.first_threshold, self.first_threshold + gaps.cumsum(dim=1)), dim=1)
        return scores.unsqueeze(-1) - thresholds
