# Model artifacts

`v0.1.0/` contains the deployable downstream models produced by:

```bash
PYTHONPATH=src python src/train_final.py
```

The API expects `artifacts/v0.1.0/manifest.json` plus the target-specific
`.joblib` pipelines. If you are preparing this repository from the EC2 working
copy, copy the already-trained files from that directory before publishing.
