"""
classifiers.py

Neural classifiers for odor labels.
"""

import torch
from chemprop.data import BatchMolGraph
from chemprop.models import MPNN
from torch import Tensor, nn


class OdorClassifier(nn.Module):
    def __init__(
        self, backbone: MPNN, n_labels: int, *, fine_tune: bool,
        hidden_dim: int = 128, dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.fine_tune = fine_tune
        self.n_labels = n_labels
        self.backbone.requires_grad_(fine_tune)
        self.head = nn.Sequential(
            nn.Linear(backbone.message_passing.output_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_labels)
        )

    def forward(self, batch: BatchMolGraph) -> Tensor:
        if self.fine_tune:
            features = self.backbone.fingerprint(batch)
        else:
            with torch.no_grad():
                features = self.backbone.fingerprint(batch)
        return self.head(features)


class FeatureMLP(nn.Module):
    def __init__(self, input_dim: int, n_outputs: int = 49, hidden_dim: int = 128, dropout: float = 0.1) -> None:
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim // 2, n_outputs)
        )

    def forward(self, features: Tensor) -> Tensor:
        return self.network(features)
