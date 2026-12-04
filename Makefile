PY := ./.venv/bin/python

.PHONY: setup gpu verify scrape pools agreement splits baseline distilbert embed perlabel ablate signif plots compare bundle smoke clean-smoke
setup:      ; python3 -m venv .venv && ./.venv/bin/pip install -q -r requirements.txt
gpu:        ; ./.venv/bin/pip install -q -r requirements-gpu.txt
verify:     ; $(PY) -m src.verify_games
scrape:     ; $(PY) -m src.scrape
pools:      ; $(PY) -m src.sample --split train_val && $(PY) -m src.sample --split test
agreement:  ; $(PY) -m src.agreement
splits:     ; $(PY) -m src.build_splits
baseline:   ; $(PY) -m src.baseline_tfidf
distilbert: ; $(PY) -m src.distilbert_train
embed:      ; $(PY) -m src.embed_linear
perlabel:   ; $(PY) scripts/per_label_select.py
ablate:     ; $(PY) scripts/ablations.py
signif:     ; $(PY) scripts/significance.py --power
plots:      ; $(PY) scripts/plots.py
compare:    ; $(PY) scripts/compare_models.py
bundle:     ; $(PY) scripts/make_colab_bundle.py
smoke:      ; $(PY) scripts/smoke_offline.py /tmp/cs441_smoke
clean-smoke:; rm -rf /tmp/cs441_smoke
