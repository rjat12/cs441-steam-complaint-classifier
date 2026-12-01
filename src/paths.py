import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path(os.environ.get("CS441_CONFIG", ROOT / "config" / "games.yaml"))
# CS441_DATA lets the offline smoke test run against a throwaway directory
DATA = Path(os.environ.get("CS441_DATA", ROOT / "data"))
RAW = DATA / "raw"
POOL = DATA / "pool"
ANNOTATIONS = DATA / "annotations"
SPLITS = DATA / "splits"
MODELS = DATA.parent / "models" if os.environ.get("CS441_DATA") else ROOT / "models"
REPORTS = DATA.parent / "reports" if os.environ.get("CS441_DATA") else ROOT / "reports"

for _p in (RAW, POOL, ANNOTATIONS, SPLITS, MODELS, REPORTS):
    _p.mkdir(parents=True, exist_ok=True)


def load_config():
    import yaml
    with open(CONFIG) as fh:
        return yaml.safe_load(fh)
