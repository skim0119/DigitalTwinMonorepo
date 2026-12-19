CXXFLAGS = -O3 -std=c++17 -Wall -Wextra -fPIC
export MPLBACKEND = Agg
export MPLCONFIGDIR ?= /tmp/ac-mpl
PYTHON ?= ../../../.venv/bin/python
.PHONY: all paper graphics check reproduce movie
all: check paper
build/arm.so: arm.cpp spiking.h network.h circuits.h fixed_reflex.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) -shared $< -o $@

DEPLOY = ../../../research/reactive-compliance/deployment_loihi
PAPER = ../../../manuscript/reactive-compliance
PLANT = $(DEPLOY)/plant.cpp $(DEPLOY)/local_ei.h $(DEPLOY)/surrogate.h controller.cpp arm.cpp spiking.h network.h circuits.h fixed_reflex.h

$(DEPLOY)/build/paths.so: $(DEPLOY)/paths.cpp $(PLANT)
	mkdir -p $(DEPLOY)/build
	$(CXX) $(CXXFLAGS) -shared $< -o $@

$(DEPLOY)/build/work_speed.so: $(DEPLOY)/work_speed.cpp $(PLANT)
	mkdir -p $(DEPLOY)/build
	$(CXX) $(CXXFLAGS) -shared $< -o $@

.PHONY: libraries
libraries: build/arm.so $(DEPLOY)/build/paths.so $(DEPLOY)/build/work_speed.so
graphics: libraries
	$(PYTHON) figures.py
	$(PYTHON) sensory_report.py > build/sensory-stats.txt
	$(PYTHON) field_evidence.py --plot > build/field-stats.txt

paper: graphics
	latexmk -pdf -halt-on-error -interaction=nonstopmode -outdir=build main.tex > build/typeset.log
	latexmk -pdf -halt-on-error -interaction=nonstopmode -outdir=build supplement.tex > build/supplement-typeset.log
	cp build/main.pdf paper.pdf
	cp build/supplement.pdf supplement.pdf
	pdfinfo supplement.pdf | grep -E '^Pages: +4$$'
	pdfinfo paper.pdf | grep -E '^Pages: +6$$'
	! grep -E 'Overfull|undefined references|undefined citations|LaTeX Warning:|multiply defined' build/main.log build/supplement.log
	pdffonts paper.pdf > build/fonts.txt
	pdffonts supplement.pdf >> build/fonts.txt
	for f in figures/*.pdf; do pdffonts "$$f" | grep -q TimesNewRoman || exit 1; done
	! grep -E 'Type 3|[[:space:]]no[[:space:]]+yes[[:space:]]' build/fonts.txt
	pdftoppm -r 95 -png paper.pdf build/page
	pdftoppm -r 95 -png supplement.pdf build/supp-page
	pdftotext -layout paper.pdf build/layout.txt

check: build/arm.so
	$(CC) -std=c99 -pedantic -Wall -Wextra -Werror test_fixed.c -o build/testfixed
	build/testfixed
	$(PYTHON) verify_matched.py > build/comparisons.txt
	$(PYTHON) verify_primary.py
	$(PYTHON) check_tables.py
	$(PYTHON) verify_sensory.py
	$(PYTHON) field_evidence.py
	$(PYTHON) verify_cpg.py
	$(PYTHON) -c "import spiking; spiking.verify()"
	$(PYTHON) verify.py
	$(PYTHON) analysis.py > build/estimates.txt

build/render.so: render.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) -shared $< -o $@

movie: build/arm.so build/render.so
	$(PYTHON) movie.py

reproduce: build/arm.so
	$(PYTHON) experiments.py
	$(PYTHON) coupling.py
	$(PYTHON) neural.py
	$(PYTHON) compare.py
	$(PYTHON) competition.py
	$(PYTHON) spiking.py
	$(PYTHON) primary.py
	$(MAKE) check package movie

.PHONY: primary
primary: build/arm.so
	$(PYTHON) primary.py
	$(MAKE) check package movie

.PHONY: package
package: paper
	zip -q -X -FS $(PAPER)/paper-source.zip main.tex references.tex field_rows.tex supplement.tex ieeeconf.cls figures/encounter.pdf figures/response.pdf figures/cycle.pdf figures/maps.pdf figures/shapes.pdf figures/sensory.pdf figures/fields.pdf
	unzip -tq $(PAPER)/paper-source.zip

.PHONY: sensory sensory-check sensory-movie
sensory: build/arm.so
	$(PYTHON) sensory.py
	$(MAKE) sensory-check sensory-movie

sensory-check: build/arm.so
	$(PYTHON) verify_sensory.py
	$(PYTHON) sensory_report.py

sensory-movie: build/arm.so build/render.so
	$(PYTHON) movie.py --sensory
