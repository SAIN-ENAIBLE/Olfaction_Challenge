"""Neural networks for odor prediction."""

import torch
from chemprop.data import BatchMolGraph
from chemprop.models import MPNN
from torch import Tensor, nn


class OdorClassifier(nn.Module):
    def __init__(self, backbone: MPNN, n_labels: int, *, fine_tune: bool) -> None:
        super().__init__()
        self.backbone = backbone
        self.fine_tune = fine_tune
        self.n_labels = n_labels
        self.backbone.requires_grad_(fine_tune)
        self.head = nn.Sequential(
            nn.Linear(backbone.message_passing.output_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, n_labels)
        )

    def forward(self, batch: BatchMolGraph) -> Tensor:
        if self.fine_tune:
            features = self.backbone.fingerprint(batch)
        else:
            with torch.no_grad():
                features = self.backbone.fingerprint(batch)
        return self.head(features)

