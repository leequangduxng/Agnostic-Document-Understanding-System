.PHONY: install test lint run-sample

install:
	pip install -r requirements.txt

test:
	pytest -q

lint:
	black .
	flake8

run-sample:
	python -m src.adu.train --config configs/default.yaml
