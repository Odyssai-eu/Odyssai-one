"""Le runner mlx-lm charge un modele qui apporte son architecture (`model_file`), sans poids reels."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

RUNNER = Path(__file__).resolve().parents[1] / "vendor" / "runner.py"

ARCH = """
from dataclasses import dataclass
import mlx.nn as nn
from mlx_lm.models.base import BaseModelArgs

@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "maison"

class Model(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.head = nn.Linear(2, 2, bias=False)
"""


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location("vendor_runner_model_file", RUNNER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    # Lance comme script, le runner trouve ses modules voisins (loop_detect) dans son dossier.
    sys.path.insert(0, str(RUNNER.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(RUNNER.parent))
    return module


def test_a_model_folder_with_its_own_architecture_loads(runner, tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "maison", "model_file": "maison.py"}))
    (tmp_path / "maison.py").write_text(ARCH)
    mx.save_safetensors(str(tmp_path / "model.safetensors"), {"head.weight": mx.ones((2, 2))})
    model, config = runner._load_model_strict(tmp_path, lazy=False)
    assert config["model_type"] == "maison"
    assert type(model).__module__ == "custom_model"
