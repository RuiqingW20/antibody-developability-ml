# Engineering milestones

## Completed

- ESM2 VH/VL representation extraction
- Hierarchical-cluster grouped CV
- Final `StandardScaler -> PCA -> Ridge` artifacts
- Versioned model manifest
- Standalone CLI inference
- FastAPI `/health`, `/predict`, and `/predict/batch`
- Docker packaging

## Recommended next steps

1. Pin exact dependency versions after a known-good Docker build.
2. Add API integration tests with a tiny mocked encoder/predictor.
3. Add a CI workflow for unit tests and Docker build checks.
4. Optionally publish model artifacts separately from source code when versions grow.
