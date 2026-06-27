# Checkpoints

Trained weights are hosted off-repo and fetched here. Paste the links into
[`data/sources.json`](../data/sources.json), then:

```bash
pip install gdown                         # only needed for Google Drive links
python data/download.py --models all      # or a single name, e.g. graspfc_ptx_cf
```

Each model lands in its own directory, with this run-directory layout:

```
checkpoints/<model>/
├── best_model.pt      a plain state_dict
├── config.json        architecture + data hyperparameters
└── metrics.json       natural and CF-pair scores, decision threshold per split
```

## Loading one into the audit

The audit needs a `Predictor` with a `score()` method (see
[`audit/example_predictor.py`](../audit/example_predictor.py)). The model
architectures live in the repositories that define them, so the wrapper imports
the network there and loads the state_dict here:

- **GraspFC-NNet / Conv3D / PTX** : architectures in the separate feasibility
  benchmark repo (`src/mlp.py`, `src/cnn.py`, `src/ptv3.py`).
- **SceneCollisionNet, PIGINet, NFC, AGFP-Net, GRN** : their own repositories
  (see [docs/models.md](../docs/models.md) for links and regimes).

```python
import json, torch
cfg = json.load(open("checkpoints/graspfc_ptx_cf/config.json"))
sd  = torch.load("checkpoints/graspfc_ptx_cf/best_model.pt", map_location="cpu")
net = build_from(cfg)            # from the feasibility benchmark repo
net.load_state_dict(sd); net.eval()
```

Weights are ignored by git (only this note is tracked); the download script
repopulates the directory.
