# Reproduce everything from the repo root. Run `make help` for the list.
PY ?= python
CFG ?= config.yaml

.PHONY: help install font split stats eda cache train-loc train-crnn train-svm train ablations \
        eval-val eval-test eval-ood eval figures samples app api manifest test smoke docker-build docker-run clean-synthetic

help:
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-16s %s\n", $$1, $$2}'

install: ## install Python dependencies
	$(PY) -m pip install -r requirements.txt

font: ## download the Noto Sans SC font used for Chinese text
	$(PY) scripts/download_font.py

split: ## week 1, once: build the frozen split CSVs from the official CCPD lists
	$(PY) -m src.data.split --config $(CFG)

stats: ## fit normalization mean/std on train and write them to config.yaml
	$(PY) -m src.data.normstats --config $(CFG)

eda: ## week 1 EDA figures into reports/figures/eda
	$(PY) -m src.data.eda --config $(CFG)

cache: ## warp ground-truth crops once (speeds up CRNN training)
	$(PY) -m src.train.cache --config $(CFG) --splits train val

train-loc: ## train LocNet
	$(PY) -m src.train.train_loc --config $(CFG)

train-crnn: ## train the CRNN-CTC recognizer (Model A)
	$(PY) -m src.train.train_crnn --config $(CFG)

train-svm: ## segment + HOG + SVM grid search (Model B)
	$(PY) -m src.train.train_svm --config $(CFG)

train: train-loc train-crnn train-svm ## train all three models

ablations: ## E5 ablations, validation only
	$(PY) -m src.train.train_crnn --config $(CFG) --set augment.enabled=false crnn.weights_name=crnn_noaug.pt
	$(PY) -m src.train.train_crnn --config $(CFG) --set crnn.head=multihead crnn.weights_name=crnn_7head.pt
	$(PY) -m src.train.train_crnn --config $(CFG) --set crnn.use_lstm=false crnn.weights_name=crnn_convonly.pt
	$(PY) -m src.train.train_svm --config $(CFG) --set svm.pca_variance=null svm.weights_name=hog_svm_nopca.joblib
	$(PY) -m src.eval.ablations --config $(CFG)

eval-val: ## E1-E4, E6-E8 on val; freezes the accept/review thresholds
	$(PY) -m src.eval.evaluate --config $(CFG) --split val

eval-test: ## week 5, ONCE: final test run after models are frozen
	$(PY) -m src.eval.evaluate --config $(CFG) --split test --open-test-set

eval-ood: ## week 5: CCPD-Green out-of-distribution run (E9)
	$(PY) -m src.eval.evaluate --config $(CFG) --split ood --open-test-set

eval: eval-val ## alias for eval-val (the test run is deliberately a separate target)

figures: ## report figures (use SPLIT=test after the test run)
	$(PY) -m src.eval.figures --config $(CFG) --split $(or $(SPLIT),val)

samples: ## copy 10 test images into app/samples for the GUI
	$(PY) scripts/pick_samples.py

app: ## run the GUI
	streamlit run app/app.py

test: ## unit + smoke tests
	$(PY) -m pytest -q

smoke: ## run the whole pipeline on a tiny synthetic dataset
	$(PY) scripts/smoke_pipeline.py

api: ## run the REST API on http://localhost:8000 (docs at /docs); needs PLATE_API_KEYS
	$(PY) -m uvicorn src.service.api:app --host 127.0.0.1 --port 8000

manifest: ## hash the release weights into weights/manifest.json (VERSION=x.y.z)
	$(PY) scripts/make_manifest.py --version $(VERSION)

docker-build: ## CPU image (API by default, console via docker compose)
	docker build -t plate-reader .

docker-run: ## API on :8000 and console on :8501, shared event store (needs .env)
	docker compose up -d

clean-synthetic:
	rm -rf data/synthetic
