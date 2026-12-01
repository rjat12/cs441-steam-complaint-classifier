PY := ./.venv/bin/python

.PHONY: setup verify scrape pools agreement splits baseline smoke clean-smoke
setup:      ; python3 -m venv .venv && ./.venv/bin/pip install -q -r requirements.txt
verify:     ; $(PY) -m src.verify_games
scrape:     ; $(PY) -m src.scrape
pools:      ; $(PY) -m src.sample --split train_val && $(PY) -m src.sample --split test
agreement:  ; $(PY) -m src.agreement
splits:     ; $(PY) -m src.build_splits
baseline:   ; $(PY) -m src.baseline_tfidf
smoke:      ; $(PY) scripts/smoke_offline.py /tmp/cs441_smoke
clean-smoke:; rm -rf /tmp/cs441_smoke
