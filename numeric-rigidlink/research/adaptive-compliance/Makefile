CXXFLAGS = -O3 -std=c++17 -Wall -Wextra -fPIC
export MPLBACKEND = Agg
export MPLCONFIGDIR ?= /tmp/ac-mpl
PYTHON ?= ../../../.venv/bin/python
.PHONY: all paper graphics check reproduce movie
all: check paper
build/arm.so: arm.cpp network.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) -shared $< -o $@

graphics: build/arm.so
	$(PYTHON) figures.py

paper: graphics
	latexmk -pdf -halt-on-error -interaction=nonstopmode -outdir=build main.tex > build/typeset.log
	cp build/main.pdf paper.pdf
	pdfinfo paper.pdf | grep -E '^Pages: +6$$'
	! grep -E 'Overfull|undefined references|undefined citations|LaTeX Warning:|multiply defined' build/main.log
	pdffonts paper.pdf > build/fonts.txt
	! grep -E 'Type 3|[[:space:]]no[[:space:]]+yes[[:space:]]' build/fonts.txt
	pdftoppm -r 95 -png paper.pdf build/page
	pdftotext -layout paper.pdf build/layout.txt

check: build/arm.so
	$(PYTHON) verify.py
	$(PYTHON) analysis.py > build/estimates.txt

movie: build/arm.so
	$(PYTHON) movie.py

reproduce: build/arm.so
	$(PYTHON) experiments.py
	$(PYTHON) coupling.py
	$(PYTHON) neural.py
	$(MAKE) check paper movie

.PHONY: package
package: paper
	zip -q -X paper-source.zip main.tex references.tex ieeeconf.cls figures/*.pdf
	unzip -tq paper-source.zip
