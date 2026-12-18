PYTHON ?= python3
VENV := .venv
VENV_PYTHON := $(VENV)/bin/python

.PHONY: setup pipeline dashboard

setup:
	$(PYTHON) -m venv $(VENV)
	$(VENV_PYTHON) -m pip install -r requirements.txt

pipeline:
	$(VENV_PYTHON) load_data.py
	$(VENV_PYTHON) analysis.py

dashboard:
	$(VENV_PYTHON) -m streamlit run app.py --server.address=0.0.0.0 --server.port=8501 --server.headless=true
