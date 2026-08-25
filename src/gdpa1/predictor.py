from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

from .representation import ESM2AntibodyEncoder


class DevelopabilityPredictor:
    """Load versioned downstream artifacts and predict from VH/VL sequences."""

    def __init__(self, artifact_dir: str | Path, device: str | None = None):
        self.artifact_dir = Path(artifact_dir)
        manifest_path = self.artifact_dir / "manifest.json"
        with manifest_path.open("r", encoding="utf-8") as f:
            self.manifest = json.load(f)

        self.encoder = ESM2AntibodyEncoder(
            model_name=self.manifest["encoder"], device=device
        )
        expected_dim = int(self.manifest["embedding_dim"])
        actual_dim = 2 * self.encoder.hidden_size
        if expected_dim != actual_dim:
            raise ValueError(
                f"Encoder/artifact dimension mismatch: expected {expected_dim}, "
                f"got {actual_dim}."
            )

        self.models = {
            target: joblib.load(self.artifact_dir / metadata["artifact"])
            for target, metadata in self.manifest["targets"].items()
        }

    @property
    def targets(self) -> list[str]:
        return list(self.models)

    def predict(
        self,
        vh_sequences: list[str],
        vl_sequences: list[str],
        batch_size: int = 16,
    ) -> list[dict[str, float]]:
        X = self.encoder.encode_antibodies(
            vh_sequences, vl_sequences, batch_size=batch_size
        )
        output = [dict() for _ in range(X.shape[0])]
        for target, model in self.models.items():
            values = np.asarray(model.predict(X), dtype=float)
            for row, value in zip(output, values):
                row[target] = float(value)
        return output
