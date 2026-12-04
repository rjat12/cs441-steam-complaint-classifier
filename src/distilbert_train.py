"""Proposed model: fine-tuned DistilBERT with two sigmoid outputs (multi-label).

Same data, same metric harness and the same selection policy as the TF-IDF
baseline, so the comparison in the write-up is apples to apples:

  * epoch count *and* both thresholds are chosen on out-of-fold predictions over
    train+val, with folds grouped by game. Tuning a precision >= 0.80 threshold on
    the 343-row val split alone rests on about six `story` reviews and does not
    transfer (see docs/data_provenance.md); grouped OOF gives ~300 `story`
    positives to estimate precision from.
  * the model is then refit on all of train+val for the chosen number of epochs
  * the test split is scored exactly once, with the frozen thresholds

Long reviews are truncated head+tail, not head-only: in this corpus the
complaint is often the last sentence of an otherwise positive review, and
10% of reviews are longer than the window.

Runs on CUDA (Colab), Apple MPS, or CPU. Needs torch + transformers, which are
not in this project's venv -- see notebooks/distilbert_colab.ipynb.

Usage:
    python -m src.distilbert_train --epochs 4 --folds 5
"""
import argparse
import json
import random

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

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


def encode(tok, texts, max_len, mode, torch):
    """Tokenise to a fixed window. mode='head_tail' keeps both ends of long texts."""
    budget = max_len - 2  # [CLS] ... [SEP]
    head = budget // 2
    tail = budget - head
    ids_out, mask_out = [], []
    for t in texts:
        ids = tok(t, add_special_tokens=False)["input_ids"]
        if len(ids) > budget:
            ids = ids[:head] + ids[-tail:] if mode == "head_tail" else ids[:budget]
        ids = [tok.cls_token_id] + ids + [tok.sep_token_id]
        mask = [1] * len(ids)
        pad = max_len - len(ids)
        ids_out.append(ids + [tok.pad_token_id] * pad)
        mask_out.append(mask + [0] * pad)
    return {"input_ids": torch.tensor(ids_out), "attention_mask": torch.tensor(mask_out)}


def scores_for(model, enc, n, device, batch_size, torch):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, n, batch_size):
            batch = {k: v[i:i + batch_size].to(device) for k, v in enc.items()}
            out.append(torch.sigmoid(model(**batch).logits).float().cpu().numpy())
    return np.vstack(out)


def fine_tune(enc_tr, y_tr, args, device, torch, eval_sets=()):
    """Train for args.epochs, returning scores on each eval set after every epoch.

    eval_sets: list of (enc, n). Returns list over epochs of list over eval sets.
    """
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(LABELS), problem_type="multi_label_classification"
    ).to(device)

    pos_weight = None
    if not args.no_pos_weight:
        pos = y_tr.sum(axis=0)
        neg = len(y_tr) - pos
        pos_weight = torch.tensor(np.clip(neg / np.maximum(pos, 1), 1.0, 10.0),
                                  dtype=torch.float32, device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    ds = TensorDataset(enc_tr["input_ids"], enc_tr["attention_mask"], torch.tensor(y_tr))
    dl = DataLoader(ds, batch_size=args.bs, shuffle=True, drop_last=False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = max(args.epochs * len(dl), 4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=total_steps,
        # >= 2 warmup steps: OneCycleLR divides by zero if a phase is empty,
        # which a short smoke run (few steps) would otherwise trigger
        pct_start=max(0.1, 2 / total_steps), anneal_strategy="linear")

    per_epoch = []
    for _ in range(args.epochs):
        model.train()
        running = 0.0
        for ids, mask, y in dl:
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(input_ids=ids, attention_mask=mask).logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += loss.item() * len(y)
        per_epoch.append({
            "loss": running / len(ds),
            "scores": [scores_for(model, enc, n, device, args.bs * 2, torch)
                       for enc, n in eval_sets],
        })
    return model, per_epoch


def main():
    import torch
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--epochs", type=int, default=4,
                    help="max epochs; the count used is chosen on OOF macro-F1")
    ap.add_argument("--folds", type=int, default=5,
                    help="grouped-by-game CV folds for epoch/threshold selection; "
                         "0 falls back to tuning on the val split")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=320)
    ap.add_argument("--truncation", default="head_tail", choices=["head_tail", "head"])
    ap.add_argument("--seed", type=int, default=441)
    ap.add_argument("--min-precision", type=float, default=0.80)
    ap.add_argument("--no-pos-weight", action="store_true")
    ap.add_argument("--tag", default="",
                    help="suffix for report/model filenames, for ablation runs")
    ap.add_argument("--no-val-check", action="store_true",
                    help="skip the extra train-only -> held-out-val-games run")
    args = ap.parse_args()

    device = pick_device(torch)
    set_seed(args.seed, torch)
    print(f"device: {device}  |  {args.model}  max_len={args.max_len} ({args.truncation})")

    tr, tr_txt, ytr = load("train")
    va, va_txt, yva = load("val")
    te, te_txt, yte = load("test")
    print(f"train {len(tr)} | val {len(va)} | test {len(te)}")

    tok = AutoTokenizer.from_pretrained(args.model)
    full_txt = tr_txt + va_txt
    y_full = np.vstack([ytr, yva])
    groups = np.concatenate([tr["game"].values, va["game"].values])
    strata_full = np.concatenate([tr["stratum"].values, va["stratum"].values])

    enc_full = encode(tok, full_txt, args.max_len, args.truncation, torch)
    enc_va = encode(tok, va_txt, args.max_len, args.truncation, torch)
    enc_te = encode(tok, te_txt, args.max_len, args.truncation, torch)

    def sub(enc, idx):
        return {k: v[idx] for k, v in enc.items()}

    history = []
    if args.folds >= 2:
        print(f"\nselection: grouped {args.folds}-fold OOF over "
              f"{len(full_txt)} rows / {len(set(groups))} games, up to {args.epochs} epochs")
        oof = np.zeros((args.epochs, len(full_txt), len(LABELS)))
        gkf = GroupKFold(n_splits=args.folds)
        for f, (tr_i, ev_i) in enumerate(gkf.split(full_txt, y_full, groups), 1):
            set_seed(args.seed + f, torch)
            _, per_epoch = fine_tune(sub(enc_full, tr_i), y_full[tr_i], args, device, torch,
                                     eval_sets=[(sub(enc_full, ev_i), len(ev_i))])
            for e, rec in enumerate(per_epoch):
                oof[e, ev_i] = rec["scores"][0]
            print(f"  fold {f}/{args.folds}  games held out: "
                  f"{sorted(set(groups[ev_i]))[:3]}...  "
                  f"losses {[round(r['loss'], 3) for r in per_epoch]}")

        best = None
        for e in range(args.epochs):
            thr = tune_thresholds(y_full, oof[e], min_precision=args.min_precision)
            res = evaluate(y_full, oof[e], thr, strata=strata_full,
                           name=f"distilbert {e + 1} epochs [train+val OOF]",
                           min_precision=args.min_precision)
            history.append({"epochs": e + 1, "oof_macro_f1": res["macro_f1"]})
            print(f"  {e + 1} epoch(s)  OOF macro-F1 {res['macro_f1']:.3f}  "
                  + "  ".join(f"{l} P{res['per_label'][l]['precision']:.2f}/"
                              f"R{res['per_label'][l]['recall']:.2f}" for l in LABELS))
            if best is None or res["macro_f1"] > best[0]:
                best = (res["macro_f1"], e + 1, thr, res)
        _, n_epochs, thr, sel_res = best
        print(f"\nselected {n_epochs} epoch(s), thresholds "
              + ", ".join(f"{l}={thr[l]['threshold']}" for l in LABELS))
        print_report(sel_res)
    else:
        n_epochs, thr, sel_res = args.epochs, None, None

    # single-fold comparator: train only -> held-out val games
    if not args.no_val_check:
        args_vc = argparse.Namespace(**{**vars(args), "epochs": n_epochs})
        set_seed(args.seed, torch)
        _, per_epoch = fine_tune(sub(enc_full, np.arange(len(tr))), ytr, args_vc, device, torch,
                                 eval_sets=[(enc_va, len(va_txt))])
        sv = per_epoch[-1]["scores"][0]
        if thr is None:
            thr = tune_thresholds(yva, sv, min_precision=args.min_precision)
            print("\nthresholds tuned on val (no OOF): "
                  + ", ".join(f"{l}={thr[l]['threshold']}" for l in LABELS))
        sel_res = sel_res or evaluate(yva, sv, thr, strata=va["stratum"].values,
                                      name="distilbert [val]", min_precision=args.min_precision)
        print_report(evaluate(yva, sv, thr, strata=va["stratum"].values,
                              name=f"distilbert {n_epochs}ep [held-out val games]",
                              min_precision=args.min_precision))

    # refit on train+val, score test once
    print(f"\nrefit on {len(full_txt)} rows for {n_epochs} epoch(s), then test")
    args_final = argparse.Namespace(**{**vars(args), "epochs": n_epochs})
    set_seed(args.seed, torch)
    model, per_epoch = fine_tune(enc_full, y_full, args_final, device, torch,
                                 eval_sets=[(enc_te, len(te_txt))])
    ste = per_epoch[-1]["scores"][0]
    for l in LABELS:
        if not thr[l]["met_precision_target"]:
            print(f"  ! no threshold reached precision {args.min_precision} for '{l}'")
    test_res = evaluate(yte, ste, thr, strata=te["stratum"].values,
                        name="DistilBERT fine-tuned [test]", min_precision=args.min_precision)
    print_report(test_res)

    out_dir = MODELS / f"distilbert{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    with open(out_dir / "thresholds.json", "w") as fh:
        json.dump(thr, fh, indent=2)
    save_report({"history": history, "epochs_used": n_epochs,
                 "selection": sel_res, "test": test_res, "args": vars(args)},
                REPORTS / f"distilbert{args.tag}.json")

    pd.DataFrame({"item_id": te["item_id"],
                  **{f"{l}_score": ste[:, k] for k, l in enumerate(LABELS)}}
                 ).to_csv(REPORTS / f"distilbert{args.tag}_test_scores.csv", index=False)

    err = te.copy()
    for k, lab in enumerate(LABELS):
        err[f"{lab}_score"] = ste[:, k].round(3)
        err[f"{lab}_pred"] = (ste[:, k] >= thr[lab]["threshold"]).astype(int)
    wrong = err[(err["perf_pred"] != err["perf"]) | (err["story_pred"] != err["story"])]
    err_path = REPORTS / f"distilbert{args.tag}_test_errors.csv"
    wrong.to_csv(err_path, index=False)
    print(f"wrote {len(wrong)} test errors -> {err_path}")


if __name__ == "__main__":
    main()
