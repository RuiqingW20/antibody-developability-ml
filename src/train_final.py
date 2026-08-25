from __future__ import annotations

import argparse
from pathlib import Path

from gdpa1.training import DEFAULT_TARGETS, train_and_save


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train deployable GDPa1 ESM2 + PCA + Ridge artifacts."
    )
    parser.add_argument("--data-path", type=Path, default=Path("data/GDPa1.parquet"))
    parser.add_argument(
        "--embedding-path",
        type=Path,
        default=Path("embeddings/esm2_t30_150M_vh_vl_embeddings.npz"),
    )
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts/v0.1.0"))
    parser.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS)
    parser.add_argument("--model-version", default="0.1.0")
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    train_and_save(
        data_path=args.data_path,
        embedding_path=args.embedding_path,
        artifact_dir=args.artifact_dir,
        targets=args.targets,
        model_version=args.model_version,
        n_jobs=args.n_jobs,
    )
    print(f"Saved deployable artifacts to: {args.artifact_dir}")


if __name__ == "__main__":
    main()
