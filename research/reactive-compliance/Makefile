# Offline only. Invoke from research/reactive-compliance.
ROOT := $(abspath ../..)
NUM := $(ROOT)/numeric-rigidlink/research/reactive-compliance
PYTHON ?= $(ROOT)/.venv/bin/python
export MPLBACKEND := Agg
export MPLCONFIGDIR ?= $(ROOT)/data/reactive-compliance/derived/mpl
.PHONY: help links catalog controllers verify paper reproduce fields async
help:
	@echo 'Offline targets: links catalog controllers verify paper reproduce fields async. Read README.md before regenerating outputs.'
links:
	python3 link_inputs.py
catalog:
	python3 catalog.py
controllers: links
	PYTHONPATH="$(CURDIR)/experiment:$(CURDIR)/support:$(ROOT)" "$(PYTHON)" -m unittest discover -s tests
verify: controllers
	$(MAKE) -C "$(NUM)" PYTHON="$(PYTHON)" check
paper: links
	$(MAKE) -C "$(NUM)" PYTHON="$(PYTHON)" package
reproduce: links
	$(MAKE) -C "$(NUM)" PYTHON="$(PYTHON)" sensory
	$(MAKE) -C "$(NUM)" PYTHON="$(PYTHON)" reproduce
fields: links
	$(MAKE) -C "$(NUM)" libraries
	cd deployment_loihi && for flag in '' '--grazing'; do "$(PYTHON)" random_field.py $$flag && "$(PYTHON)" random_report.py $$flag || exit 1; done
	cd deployment_loihi && "$(PYTHON)" random_confirm.py
async: links
	$(MAKE) -C deployment_loihi PYTHON="$(PYTHON)" async-study DELAY_CSV="$(CURDIR)/deployment_loihi/build/async/direct_latency.csv"
