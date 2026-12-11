PYTHON ?= python
TRAIN ?= train_binar.csv
TEST ?= test_binar.csv
MODEL ?= models/device_risk_model.joblib
REPORTS ?= reports
ALERT_RATE ?= 0.10

.PHONY: all install eda train predict test

all: eda train predict

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

eda:
	$(PYTHON) -m device_risk.eda --train $(TRAIN) --test $(TEST) --reports-dir $(REPORTS)

train:
	$(PYTHON) -m device_risk.train --train $(TRAIN) --test $(TEST) \
		--validation-scheme temporal_data16 --sanity-scheme stratified \
		--model-out $(MODEL) --reports-dir $(REPORTS) \
		--alert-rate $(ALERT_RATE) --seed 42 \
		--catboost-iterations 200 --catboost-depth 6 \
		--final-fit all

predict:
	$(PYTHON) -m device_risk.predict --input $(TEST) --model $(MODEL) --out $(REPORTS)/predictions.csv

test:
	$(PYTHON) -m pytest -q
