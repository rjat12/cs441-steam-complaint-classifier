"""Zip the minimum needed to fine-tune DistilBERT on Colab's GPU.

The bundle is code + labelled splits only: no raw scrape, no models, no reports.

Usage:  python scripts/make_colab_bundle.py [out.zip]
"""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = ["__init__.py", "evaluate.py", "labels.py", "paths.py", "distilbert_train.py",
           "baseline_tfidf.py", "embed_linear.py"]
SCRIPTS = ["per_label_select.py", "compare_models.py"]
SPLITS = ["train.csv", "val.csv", "test.csv"]


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "cs441_distilbert_bundle.zip"
    missing = [s for s in SPLITS if not (ROOT / "data" / "splits" / s).exists()]
    if missing:
        raise SystemExit(f"missing splits: {missing} -- run python -m src.build_splits")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for m in MODULES:
            z.write(ROOT / "src" / m, f"src/{m}")
        for sc in SCRIPTS:
            z.write(ROOT / "scripts" / sc, f"scripts/{sc}")
        for s in SPLITS:
            z.write(ROOT / "data" / "splits" / s, f"data/splits/{s}")
        z.write(ROOT / "docs" / "annotation_codebook.md", "docs/annotation_codebook.md")
    size = out.stat().st_size / 1e6
    print(f"wrote {out} ({size:.1f} MB)")
    print("upload it in the first cell of notebooks/distilbert_colab.ipynb")


if __name__ == "__main__":
    main()
