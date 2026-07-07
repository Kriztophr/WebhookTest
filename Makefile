.PHONY: setup test lint demo api ui regression docker

setup:            ## install package + dev tools (mock provider works offline)
	pip install -e ".[dev]"

setup-full:       ## install with OpenAI + UI extras
	pip install -e ".[dev,openai,ui]"

test:             ## run the test suite
	python -m pytest

lint:             ## static checks
	ruff check src tests

demo:             ## run 50 demo docs through the pipeline, diagnose, mint evals
	forensics demo --count 50 --confirm

api:              ## start the REST API on :8000
	forensics api

ui:               ## start the Streamlit trace explorer on :8501
	forensics ui

regression:       ## re-run the accumulated eval dataset
	forensics regression

docker:           ## build and start api + ui containers
	docker compose up --build
