# GDPa1 Antibody Developability Service

An end-to-end antibody developability modeling project built on the public GDPa1 dataset. The repository covers exploratory modeling, ESM2 sequence representations, grouped cross-validation, deployable downstream model artifacts, command-line inference, a FastAPI service, and Docker packaging.

## Overview

The current production path uses separate VH and VL sequences as input. Each chain is encoded with `facebook/esm2_t30_150M_UR50D`, residue-level representations are mean pooled, the VH and VL embeddings are concatenated, and target-specific `StandardScaler -> PCA -> Ridge` pipelines generate developability predictions.

```text
VH sequence ──> ESM2 ──> mean pooling ──┐
                                        ├─> concatenate ─> scaler ─> PCA ─> Ridge ─> endpoint prediction
VL sequence ──> ESM2 ──> mean pooling ──┘
```

The default deployed endpoints are:

- HAC
- HIC
- PR_CHO
- PR_Ova
- AC-SINS pH7.4

## Repository structure

```text
.
├── data/                  # public GDPa1 dataset snapshot
├── embeddings/            # precomputed ESM2 VH/VL embeddings
├── artifacts/             # versioned deployable sklearn pipelines
├── notebooks/             # exploratory and benchmark notebooks
├── results/               # benchmark metrics and figures
├── src/
│   ├── app/               # FastAPI service
│   ├── gdpa1/             # reusable representation/training/inference modules
│   ├── extract_esm2_embeddings.py
│   ├── train_final.py
│   └── predict.py
├── tests/
├── Dockerfile
├── requirements.txt
└── LICENSE
```

## Dataset

This project uses the public **GDPa1** antibody developability dataset released by Ginkgo Bioworks:

https://huggingface.co/datasets/ginkgo-datapoints/GDPa1

The included data snapshot is intended to make the educational workflow reproducible. When redistributing or reusing the dataset, follow the source dataset's current terms and attribution requirements.

The dataset contains therapeutic antibody sequences, metadata, predefined validation folds, and multiple experimentally measured developability assays.

## Evaluation strategy

Model selection uses the provided `hierarchical_cluster_fold` as the grouping variable for cross-validation. This avoids treating closely related antibody sequences as ordinary random train/test observations and reduces sequence-similarity leakage.

For each deployed endpoint, grouped CV selects the PCA dimensionality and Ridge regularization strength. The selected pipeline is then refit on all available labeled samples for that endpoint and serialized as a `.joblib` artifact.

A representative training run produced:

| Endpoint | n | PCA components | Ridge alpha | Grouped CV MAE |
|---|---:|---:|---:|---:|
| HAC | 94 | 64 | 100 | 0.6584 |
| HIC | 242 | 128 | 1000 | 0.2087 |
| PR_CHO | 197 | 128 | 1000 | 0.1181 |
| PR_Ova | 197 | 64 | 1000 | 0.0872 |
| AC-SINS pH7.4 | 242 | 96 | 1000 | 6.4663 |

Because the assays have different numerical scales, MAE values should be interpreted within each assay rather than compared directly across endpoints.

## Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run tests:

```bash
PYTHONPATH=src pytest -q
```

## Train deployable artifacts

The repository includes precomputed ESM2 embeddings. To select hyperparameters with grouped CV, refit each final downstream model, and write versioned artifacts:

```bash
PYTHONPATH=src python src/train_final.py
```

Expected output:

```text
artifacts/v0.1.0/
├── manifest.json
├── HAC.joblib
├── HIC.joblib
├── PR_CHO.joblib
├── PR_Ova.joblib
└── AC_SINS_pH7_4.joblib
```

`manifest.json` records the encoder, feature layout, model version, target names, selected hyperparameters, sample counts, and CV MAE.

## Command-line inference

```bash
PYTHONPATH=src python src/predict.py \
  --vh "YOUR_VH_SEQUENCE" \
  --vl "YOUR_VL_SEQUENCE"
```

Example response:

```json
{
  "model_version": "0.1.0",
  "encoder": "facebook/esm2_t30_150M_UR50D",
  "predictions": {
    "HAC": 4.82,
    "HIC": 2.64,
    "PR_CHO": 0.33,
    "PR_Ova": 0.26,
    "AC-SINS_pH7.4": 10.96
  }
}
```

Values above are an example API shape, not general performance claims.

## FastAPI service

Start the API locally:

```bash
PYTHONPATH=src python -m uvicorn app.main:app \
  --host 0.0.0.0 \
  --port 8000
```

Available endpoints:

```text
GET  /health
POST /predict
POST /predict/batch
```

Health check:

```bash
curl http://localhost:8000/health
```

Single-antibody prediction:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "vh_sequence": "YOUR_VH_SEQUENCE",
    "vl_sequence": "YOUR_VL_SEQUENCE"
  }'
```

Interactive OpenAPI documentation is available at:

```text
http://localhost:8000/docs
```

## Docker

Build the image:

```bash
docker build -t gdpa1-api:v0.1.0 .
```

Run the service:

```bash
docker run --rm -p 8000:8000 gdpa1-api:v0.1.0
```

Then verify:

```bash
curl http://localhost:8000/health
```

The first start may download the ESM2 checkpoint from Hugging Face if it is not already cached in the container.

## Engineering design

The repository separates model responsibilities deliberately:

- `representation.py` owns ESM2 sequence encoding and pooling.
- `training.py` owns grouped model selection, refitting, and artifact serialization.
- `predictor.py` owns artifact loading and reusable inference.
- `app/main.py` owns HTTP request validation and API responses.
- `manifest.json` owns deployable model metadata and version information.

This keeps research notebooks out of the production inference path and allows the same predictor to be used by the CLI, API, tests, or a future batch pipeline.

## Notes and limitations

- This is an educational/research project, not a validated clinical or manufacturing decision system.
- The downstream models are simple linear baselines on frozen ESM2 representations.
- Different GDPa1 assays have different scales, missingness patterns, and sample counts.
- Performance should be assessed per endpoint and compared against appropriate baselines before practical use.
- Future work could add calibrated uncertainty estimates, richer multi-task heads, sequence-aware batching, and registry-backed artifact management.

## License

The code in this repository is released under the MIT License. Dataset use remains subject to the source dataset's own terms.
