# tests/test_model_meta.py
#
# Checks that train_model.py left the metadata file the Streamlit footer reads.

import json
from pathlib import Path

META_PATH = Path(__file__).parent.parent / "app" / "model_meta.json"


def test_model_meta_has_required_keys():
    meta = json.loads(META_PATH.read_text())

    for key in ("best_model", "mlflow_run_id", "version"):
        assert meta[key]
    assert 0 <= meta["metrics"]["accuracy"] <= 1
    assert 0 <= meta["metrics"]["f1_macro"] <= 1
