# Interconnection queue agent, common tasks.
# Uses the project venv; create it with `make install` if it does not exist.
# embed, extract, eval and app only call OpenAI with DRY_RUN=false, e.g. `make extract DRY_RUN=false`.

# interpreter used to create the venv
PYTHON ?= python3
PY := ./.venv/bin/python
PIP := ./.venv/bin/pip

.PHONY: help install data panel fetch embed extract eval app check test clean

help:
	@echo "Targets, with the pipeline steps in the order a fresh clone runs them:"
	@echo "  install   create ./.venv if missing and install the pinned packages (PYTHON=... picks Python 3.11 to 3.14)"
	@echo "  check     show what is set up so far, with no API call"
	@echo "  data      download Berkeley Lab's queue workbook and check its checksum"
	@echo "  panel     build the DuckDB panel of PJM projects from the workbook"
	@echo "  fetch     download the PJM study PDFs for the selected projects"
	@echo "  embed     split the study PDFs into chunks and embed them"
	@echo "  extract   read the cost figures from each study into the panel"
	@echo "  eval      put the evaluation questions to the agent and check its answers"
	@echo "  app       chat with the agent in your browser"
	@echo "  test      run the test suite"
	@echo "  clean     remove __pycache__"
	@echo "embed, extract, eval and app are dry runs unless DRY_RUN=false, e.g. make app DRY_RUN=false"

install: $(PIP)
	$(PIP) install -r requirements.txt

# the pinned packages install on Python 3.11 to 3.14
$(PIP):
	@$(PYTHON) -c 'import sys; v = sys.version_info[:2]; sys.exit("Python 3.11 to 3.14 is needed, found %s. Try: make install PYTHON=python3.13" % sys.version.split()[0]) if not (3, 11) <= v <= (3, 14) else None'
	$(PYTHON) -m venv .venv

check:
	$(PY) -m src.cli setup-check

data:
	$(PY) -m src.fetch_queue

panel:
	$(PY) -m src.ingest_queue

fetch:
	$(PY) -m src.fetch_pdfs

embed:
	$(PY) -m src.ingest_pdfs

extract:
	$(PY) -m src.extract

eval:
	$(PY) -m tests.eval_questions

app:
	$(PY) -m src.app

test:
	$(PY) -m pytest -q

clean:
	find src tests -type d -name __pycache__ -prune -exec rm -rf {} +
