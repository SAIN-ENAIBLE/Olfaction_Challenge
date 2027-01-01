"""Extract molecular odor embeddings with a pretrained OpenPOM model."""

import argparse
import os
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit.Chem import Mol, MolFromSmiles, MolToSmiles, RemoveStereochemistry


def audit_pretraining_overlap(
    smiles_by_fold: dict[int, dict[str, list[str]]], training_csv: Path | None,
) -> pd.DataFrame:
    """Count exact structure matches against an OpenPOM training reference."""
    @cache
    def canonical(smiles: str) -> str:
        molecule = MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if molecule is None or molecule.GetNumAtoms() == 0:
            raise ValueError(f"Cannot audit invalid SMILES: {smiles!r}")
        RemoveStereochemistry(molecule)
        return MolToSmiles(molecule)

    known = None
    if training_csv is not None:
        training = pd.read_csv(training_csv)
        column = next((name for name in ("nonStereoSMILES", "SMILES", "smiles") if name in training), None)
        if column is None:
            raise ValueError(f"{training_csv}: no SMILES column found")
        known = {canonical(smiles) for smiles in training[column]}
        if not known:
            raise ValueError(f"{training_csv}: no molecules to audit")

    return pd.DataFrame([
        {"fold": fold, "split": split, "molecules": len(smiles),
         "overlap": None if known is None else sum(canonical(value) in known for value in smiles)}
        for fold, splits in smiles_by_fold.items()
        for split, smiles in splits.items()
    ])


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


def main() -> None:
    """Extract embeddings in the OpenPOM environment for a training runner."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("smiles", type=Path, help="NumPy array of SMILES strings")
    parser.add_argument("output", type=Path, help="Output NumPy feature matrix")
    args = parser.parse_args()
    os.environ.setdefault("DGLBACKEND", "pytorch")
    molecules = np.load(args.smiles, allow_pickle=False).tolist()
    np.save(args.output, OpenPOM(args.checkpoint)(molecules), allow_pickle=False)


if __name__ == "__main__":
    main()
