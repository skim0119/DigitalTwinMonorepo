PYTHON ?= python3
D := $(abspath ../../data/adaptive-compliance)
W := $(D)/working
N := ../../numeric-rigidlink/research/adaptive-compliance
SRC := $(CURDIR)
export PYTHONPATH := $(SRC)/experiment:$(SRC)/support:$(SRC)/analysis:$(SRC)/deployment_loihi:$(D)/loihi
export MPLCONFIGDIR := $(W)/mpl-cache
.PHONY: help integrity physical early replay movie numerical tests
help:
	@echo "Offline targets: integrity physical early replay movie numerical tests. See README.md."
integrity:
	cd "$(D)" && shasum -a 256 -c checksums.sha256
physical:
	mkdir -p "$(W)/series15"
	cp "$(D)/experiments/series15/series15.txt" "$(W)/series15/"
	cd "$(D)/experiments/series15" && $(PYTHON) "$(SRC)/analysis/compare.py" "$(W)/series15/series15.txt" > "$(W)/series15/comparison.txt"
	cmp "$(W)/series15/series15.metrics.csv" "$(D)/experiments/series15/series15.metrics.csv"
	cmp "$(W)/series15/comparison.txt" "$(D)/experiments/series15/comparison.txt"
early:
	mkdir -p "$(W)/early/physical20"
	cp "$(D)/experiments/early/physical20/blocks.txt" "$(W)/early/physical20/"
	cd "$(W)/early/physical20" && $(PYTHON) "$(SRC)/analysis/score.py" $$(cat blocks.txt)
	cd "$(W)/early/physical20" && $(PYTHON) "$(SRC)/analysis/summary.py"
replay:
	mkdir -p "$(W)/replay"
	cd "$(W)/replay" && $(PYTHON) "$(SRC)/deployment_loihi/efference.py" "$(D)/experiments/early/physical20"
	cd "$(W)/replay" && $(PYTHON) "$(SRC)/analysis/ablate.py" "$(D)/experiments/early/physical20" > ablate.txt
	cmp "$(W)/replay/comparison.json" "$(D)/experiments/early/physical20/efference/comparison.json"
movie: physical
	cd "$(W)/series15" && $(PYTHON) "$(SRC)/animation/movie.py"
numerical:
	$(MAKE) -C "$(N)" verify figures
tests:
	$(PYTHON) -m unittest discover -s tests
