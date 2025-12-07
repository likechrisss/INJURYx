
PY := python
PKG := 2_data_preparation/src

.PHONY: ingest data labels features train eval predict clean

ingest:
	$(PY) $(PKG)/injury_risk/ingest/kaggle_injuries.py
	$(PY) $(PKG)/injury_risk/ingest/arenas.py
	$(PY) $(PKG)/injury_risk/ingest/build_schedules_bref.py --start 2016 --end 2025
	$(PY) $(PKG)/injury_risk/ingest/schedules.py
	$(PY) $(PKG)/injury_risk/ingest/game_logs.py
	$(PY) $(PKG)/injury_risk/ingest/rosters.py

labels:
	$(PY) $(PKG)/injury_risk/labeling/season_labels.py

features:
	$(PY) $(PKG)/injury_risk/features/season_features.py

data: ingest labels features

train:
	$(PY) src/pipeline/train.py --config configs/train.yaml

eval:
	$(PY) src/pipeline/evaluate_rolling.py --config configs/train.yaml

predict:
	$(PY) src/pipeline/predict_season.py --season $(SEASON) --config configs/train.yaml

clean:
	rm -rf 1_datasets/interim/* 1_datasets/processed/* models/artifacts/* reports/*
