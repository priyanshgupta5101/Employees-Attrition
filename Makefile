.PHONY: install train test run docker-build docker-up

install:
	pip install -r requirements.txt

train:
	python -m src.pipelines.training_pipeline

test:
	pytest tests/

run:
	uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

docker-build:
	docker compose build

docker-up:
	docker compose up -d
