from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer


STANDARD_AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")


def clean_sequence(sequence: str) -> str:
    sequence = str(sequence).upper()
    return "".join(
        amino_acid
        for amino_acid in sequence
        if amino_acid in STANDARD_AMINO_ACIDS
    )


@torch.inference_mode()
def embed_sequences(
    sequences: list[str],
    tokenizer,
    model,
    device: torch.device,
    batch_size: int = 16,
) -> np.ndarray:
    all_embeddings: list[np.ndarray] = []

    for start in tqdm(
        range(0, len(sequences), batch_size),
        desc="Embedding sequences",
    ):
        batch_sequences = sequences[start : start + batch_size]

        encoded = tokenizer(
            batch_sequences,
            return_tensors="pt",
            padding=True,
            truncation=True,
            add_special_tokens=True,
        )

        encoded = {
            key: value.to(device)
            for key, value in encoded.items()
        }

        outputs = model(**encoded)
        hidden_states = outputs.last_hidden_state
        attention_mask = encoded["attention_mask"].bool()

        batch_embeddings = []

        for row_index in range(hidden_states.shape[0]):
            valid_positions = attention_mask[row_index].clone()

            # Exclude beginning-of-sequence token.
            valid_indices = torch.where(valid_positions)[0]

            if len(valid_indices) > 1:
                valid_positions[valid_indices[0]] = False

            # Exclude end-of-sequence token.
            valid_indices = torch.where(valid_positions)[0]

            if len(valid_indices) > 1:
                valid_positions[valid_indices[-1]] = False

            residue_embeddings = hidden_states[
                row_index,
                valid_positions,
                :
            ]

            mean_embedding = residue_embeddings.mean(dim=0)
            batch_embeddings.append(mean_embedding.cpu().numpy())

        all_embeddings.extend(batch_embeddings)

    return np.stack(all_embeddings)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("data/GDPa1.parquet"),
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path(
            "embeddings/esm2_t30_150M_vh_vl_embeddings.npz"
        ),
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="facebook/esm2_t30_150M_UR50D",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )

    args = parser.parse_args()

    df = pd.read_parquet(args.data_path)

    vh_sequences = [
        clean_sequence(sequence)
        for sequence in df["vh_protein_sequence"]
    ]

    vl_sequences = [
        clean_sequence(sequence)
        for sequence in df["vl_protein_sequence"]
    ]

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")
    print(f"Loading model: {args.model_name}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModel.from_pretrained(args.model_name)

    model = model.to(device)
    model.eval()

    vh_embeddings = embed_sequences(
        sequences=vh_sequences,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=args.batch_size,
    )

    vl_embeddings = embed_sequences(
        sequences=vl_sequences,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=args.batch_size,
    )

    args.output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        args.output_path,
        antibody_id=df["antibody_id"].to_numpy(),
        vh_embedding=vh_embeddings,
        vl_embedding=vl_embeddings,
    )

    print("Saved:", args.output_path)
    print("VH embedding shape:", vh_embeddings.shape)
    print("VL embedding shape:", vl_embeddings.shape)


if __name__ == "__main__":
    main()
