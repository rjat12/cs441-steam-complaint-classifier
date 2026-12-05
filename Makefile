PY := ./.venv/bin/python
SOUT ?= /tmp/cs441_second_pass

.PHONY: setup gpu verify scrape pools agreement vqueue vlabel vstatus vagree sexport sadd sagree splits baseline distilbert embed perlabel ablate signif plots compare bundle smoke clean-smoke
setup:      ; python3 -m venv .venv && ./.venv/bin/pip install -q -r requirements.txt
gpu:        ; ./.venv/bin/pip install -q -r requirements-gpu.txt
verify:     ; $(PY) -m src.verify_games
scrape:     ; $(PY) -m src.scrape
pools:      ; $(PY) -m src.sample --split train_val && $(PY) -m src.sample --split test
agreement:  ; $(PY) -m src.agreement
vqueue:     ; $(PY) scripts/verify_labels.py queue
vlabel:     ; $(PY) scripts/verify_labels.py label
vstatus:    ; $(PY) scripts/verify_labels.py status
vagree:     ; $(PY) scripts/verify_agreement.py
sexport:    ; $(PY) scripts/second_annotator.py export --split test --out $(SOUT)
sadd:       ; $(PY) scripts/second_annotator.py add --split test --out $(SOUT)
sagree:     ; $(PY) scripts/verify_agreement.py --other reports/second_labels.jsonl --other-name SONNET-blind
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
