"""
representation.py

Molecule fingerprints and embeddings.
Each of these are chosen based on https://arxiv.org/html/2611.08420, where it's found that fingerprints generally tracked graph and 3D shape similarity better than learned embeddings.
"""

from pathlib import Path

import numpy as np
import torch
from rdkit.Chem import Mol
from torch import Tensor, nn

if __package__:
    from .rdkit_descriptors import RDKitDescriptors as RDKitDescriptors  # noqa: PLC0414
else:
    from rdkit_descriptors import RDKitDescriptors as RDKitDescriptors  # noqa: PLC0414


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


class OpenPOM:
    """Extract odor embeddings from a local OpenPOM classification checkpoint."""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        n_tasks: int = 138,
        batch_size: int = 128,
        device: str = "cpu",
        **model_kwargs,
    ) -> None:
        """Use the demo architecture by default, with overrides for custom checkpoints."""
        try:
            from openpom.feat.graph_featurizer import (
                GraphConvConstants,
                GraphFeaturizer,
            )
            from openpom.models.mpnn_pom import MPNNPOMModel
        except (ImportError, OSError) as error:
            raise ImportError(
                "OpenPOM could not load. Use a Python environment with compatible "
                "OpenPOM, DeepChem, DGL, and DGL-LifeSci installations. "
                f"Original error: {error}"
            ) from error

        config = dict(
            node_out_feats=100,
            edge_hidden_feats=75,
            edge_out_feats=100,
            num_step_message_passing=5,
            number_atom_features=GraphConvConstants.ATOM_FDIM,
            number_bond_features=GraphConvConstants.BOND_FDIM,
            num_step_set2set=3,
            num_layer_set2set=2,
            ffn_hidden_list=[392, 392],
            ffn_embeddings=256,
            ffn_dropout_p=0.12,
            ffn_dropout_at_input_no_act=False,
        )
        config.update(model_kwargs)
        self.embedding_dim = config["ffn_embeddings"]
        self.featurizer = GraphFeaturizer()
        self.model = MPNNPOMModel(
            n_tasks=n_tasks,
            batch_size=batch_size,
            device_name=device,
            mode="classification",
            **config,
        )
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model.model.load_state_dict(state["model_state_dict"])

    @torch.inference_mode()
    def __call__(self, molecules: list[str | Mol]) -> np.ndarray:
        """Return one embedding per SMILES or RDKit molecule, in input order."""
        from deepchem.data import NumpyDataset
        from deepchem.feat.graph_data import GraphData

        if not molecules:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        graphs = self.featurizer.featurize(molecules)
        for index, graph in enumerate(graphs):
            if not isinstance(graph, GraphData):
                raise ValueError(f"OpenPOM could not featurize molecule at index {index}")
        return self.model.predict_embedding(NumpyDataset(graphs))
