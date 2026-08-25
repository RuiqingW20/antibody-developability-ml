from __future__ import annotations

import argparse
import json
from pathlib import Path

from gdpa1.predictor import DevelopabilityPredictor


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict antibody developability.")
    parser.add_argument("--vh", required=True, help="VH amino-acid sequence")
    parser.add_argument("--vl", required=True, help="VL amino-acid sequence")
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts/v0.1.0"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    args = parser.parse_args()

    predictor = DevelopabilityPredictor(args.artifact_dir, device=args.device)
    predictions = predictor.predict([args.vh], [args.vl])[0]
    payload = {
        "model_version": predictor.manifest["model_version"],
        "encoder": predictor.manifest["encoder"],
        "predictions": predictions,
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
