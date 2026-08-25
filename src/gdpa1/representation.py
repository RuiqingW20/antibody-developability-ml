from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch

STANDARD_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
DEFAULT_ENCODER = "facebook/esm2_t30_150M_UR50D"


def clean_sequence(sequence: str) -> str:
    """Normalize a protein sequence and reject inputs with no valid residues."""
    cleaned = "".join(
        aa for aa in str(sequence).upper() if aa in STANDARD_AMINO_ACIDS
    )
    if not cleaned:
        raise ValueError("Sequence contains no standard amino-acid residues.")
    return cleaned


@dataclass
class ESM2AntibodyEncoder:
    """Mean-pool ESM2 residue embeddings for VH and VL, then concatenate them."""

    model_name: str = DEFAULT_ENCODER
    device: str | None = None

    def __post_init__(self) -> None:
        from transformers import AutoModel, AutoTokenizer

        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self._device = torch.device(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name)
        self.model.to(self._device)
        self.model.eval()

    @property
    def hidden_size(self) -> int:
        return int(self.model.config.hidden_size)

    @torch.inference_mode()
    def embed_sequences(
        self,
        sequences: Iterable[str],
        batch_size: int = 16,
    ) -> np.ndarray:
        sequences = [clean_sequence(seq) for seq in sequences]
        embeddings: list[np.ndarray] = []

        for start in range(0, len(sequences), batch_size):
            batch = sequences[start : start + batch_size]
            encoded = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                add_special_tokens=True,
            )
            encoded = {k: v.to(self._device) for k, v in encoded.items()}
            hidden = self.model(**encoded).last_hidden_state
            attention = encoded["attention_mask"].bool()

            for row in range(hidden.shape[0]):
                valid = attention[row].clone()
                indices = torch.where(valid)[0]
                if len(indices) > 1:
                    valid[indices[0]] = False  # BOS
                indices = torch.where(valid)[0]
                if len(indices) > 1:
                    valid[indices[-1]] = False  # EOS

                residue_embeddings = hidden[row, valid, :]
                if residue_embeddings.shape[0] == 0:
                    raise ValueError("No residue tokens remained after token filtering.")
                embeddings.append(residue_embeddings.mean(dim=0).cpu().numpy())

        return np.stack(embeddings).astype(np.float32, copy=False)

    def encode_antibodies(
        self,
        vh_sequences: Iterable[str],
        vl_sequences: Iterable[str],
        batch_size: int = 16,
    ) -> np.ndarray:
        vh_sequences = list(vh_sequences)
        vl_sequences = list(vl_sequences)
        if len(vh_sequences) != len(vl_sequences):
            raise ValueError("VH and VL sequence counts must match.")

        vh = self.embed_sequences(vh_sequences, batch_size=batch_size)
        vl = self.embed_sequences(vl_sequences, batch_size=batch_size)
        return np.concatenate([vh, vl], axis=1)
