.PHONY: setup test build demo serve

PY      := .venv/bin/python
PIP     := .venv/bin/pip
CHROMA  := .venv/bin/chromaflow

setup:
	python3 -m venv .venv
	$(PIP) install -e '.[dev]'
	cd frontend && npm ci && npm run build

build:
	cd frontend && npm run build

test:
	PYTHONPATH= $(PY) -m pytest -q

demo:
	$(CHROMA) demo

serve:
	$(CHROMA) serve
