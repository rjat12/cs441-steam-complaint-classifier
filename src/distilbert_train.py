"""Proposed model: fine-tuned DistilBERT with two sigmoid outputs (multi-label).

Same data, same metric harness, same threshold rule as the TF-IDF baseline, so
the comparison in the write-up is apples to apples:
  * epochs are selected on validation macro-F1
  * thresholds are tuned on validation under the precision >= 0.80 constraint
  * the test split is scored exactly once, with those frozen thresholds

Runs on CUDA (Colab), Apple MPS, or CPU.

Usage:
    python -m src.distilbert_train --epochs 4
"""
import argparse
import json
import random

import numpy as np
import pandas as pd

from .evaluate import LABELS, evaluate, print_report, save_report, tune_thresholds
from .paths import MODELS, REPORTS, SPLITS


def pick_device(torch):
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed, torch):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load(name):
    df = pd.read_csv(SPLITS / f"{name}.csv")
    return df, df["review"].fillna("").tolist(), df[LABELS].values.astype("float32")


def encode(tok, texts, max_len):
    return tok(texts, truncation=True, max_length=max_len, padding="max_length",
               return_tensors="pt")


def scores_for(model, enc, y, device, batch_size, torch):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(y), batch_size):
            batch = {k: v[i:i + batch_size].to(device) for k, v in enc.items()}
            logits = model(**batch).logits
            out.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.vstack(out)


def main():
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--seed", type=int, default=441)
    ap.add_argument("--min-precision", type=float, default=0.80)
    ap.add_argument("--no-pos-weight", action="store_true",
                    help="disable positive class re-weighting")
    args = ap.parse_args()

    device = pick_device(torch)
    set_seed(args.seed, torch)
    print(f"device: {device}")

    tr, tr_txt, ytr = load("train")
    va, va_txt, yva = load("val")
    te, te_txt, yte = load("test")
    print(f"train {len(tr)} | val {len(va)} | test {len(te)}")

    tok = AutoTokenizer.from_pretrained(args.model)
    enc_tr, enc_va, enc_te = (encode(tok, t, args.max_len) for t in (tr_txt, va_txt, te_txt))

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(LABELS), problem_type="multi_label_classification"
    ).to(device)

    pos_weight = None
    if not args.no_pos_weight:
        pos = ytr.sum(axis=0)
        neg = len(ytr) - pos
        pos_weight = torch.tensor(np.clip(neg / np.maximum(pos, 1), 1.0, 10.0),
                                  dtype=torch.float32, device=device)
        print(f"pos_weight: {dict(zip(LABELS, pos_weight.tolist()))}")
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    ds = TensorDataset(enc_tr["input_ids"], enc_tr["attention_mask"], torch.tensor(ytr))
    dl = DataLoader(ds, batch_size=args.bs, shuffle=True, drop_last=False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = args.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total,
                                                pct_start=0.1, anneal_strategy="linear")

    best = None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for ids, mask, y in dl:
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            opt.zero_grad()
            logits = model(input_ids=ids, attention_mask=mask).logits
            loss = loss_fn(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += loss.item() * len(y)

        sv = scores_for(model, enc_va, yva, device, args.bs * 2, torch)
        thr = tune_thresholds(yva, sv, min_precision=args.min_precision)
        res = evaluate(yva, sv, thr, strata=va["stratum"].values,
                       name=f"distilbert epoch {epoch} [val]", min_precision=args.min_precision)
        history.append({"epoch": epoch, "train_loss": running / len(ds),
                        "val_macro_f1": res["macro_f1"]})
        print(f"epoch {epoch}  loss {running / len(ds):.4f}  val macro-F1 {res['macro_f1']:.3f}  "
              + "  ".join(f"{l} P{res['per_label'][l]['precision']:.2f}/"
                          f"R{res['per_label'][l]['recall']:.2f}" for l in LABELS))
        if best is None or res["macro_f1"] > best["macro_f1"]:
            best = {"epoch": epoch, "macro_f1": res["macro_f1"], "thresholds": thr,
                    "val_res": res,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}

    print(f"\nbest epoch: {best['epoch']} (val macro-F1 {best['macro_f1']:.3f})")
    print_report(best["val_res"])

    model.load_state_dict(best["state"])
    ste = scores_for(model, enc_te, yte, device, args.bs * 2, torch)
    test_res = evaluate(yte, ste, best["thresholds"], strata=te["stratum"].values,
                        name="DistilBERT fine-tuned [test]", min_precision=args.min_precision)
    print_report(test_res)

    out_dir = MODELS / "distilbert"
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    with open(out_dir / "thresholds.json", "w") as fh:
        json.dump(best["thresholds"], fh, indent=2)
    save_report({"history": history, "best_epoch": best["epoch"],
                 "val": best["val_res"], "test": test_res,
                 "args": vars(args)}, REPORTS / "distilbert.json")

    err = te.copy()
    for k, lab in enumerate(LABELS):
        err[f"{lab}_score"] = ste[:, k].round(3)
        err[f"{lab}_pred"] = (ste[:, k] >= best["thresholds"][lab]["threshold"]).astype(int)
    wrong = err[(err["perf_pred"] != err["perf"]) | (err["story_pred"] != err["story"])]
    wrong.to_csv(REPORTS / "distilbert_test_errors.csv", index=False)
    print(f"wrote {len(wrong)} test errors -> {REPORTS / 'distilbert_test_errors.csv'}")


if __name__ == "__main__":
    main()
