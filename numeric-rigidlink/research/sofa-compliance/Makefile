SHELL = /bin/bash
PY = ../../../.venv/bin/python
STUDY = ../adaptive-compliance
export MPLBACKEND=Agg
export MPLCONFIGDIR ?= /tmp/ac-mpl
.PHONY: setup compare refs verify results movie
setup:
	bash setup.sh

build/control.so: controller.cpp $(STUDY)/arm.cpp $(wildcard $(STUDY)/*.h)
	mkdir -p build
	$(CXX) -O3 -std=c++17 -shared -fPIC $< -o $@

build/render.so: $(STUDY)/render.cpp
	mkdir -p build
	$(CXX) -O3 -std=c++17 -shared -fPIC $< -o $@

refs: build/control.so
	$(MAKE) -C $(STUDY) build/arm.so build/render.so
	$(PY) reference.py

verify: build/control.so
	source env.sh && build/env/bin/python verify.py

compare: refs
	$(MAKE) verify
	source env.sh && build/env/bin/python batch.py
	$(MAKE) results movie

results:
	$(PY) results.py

movie: build/render.so
	$(PY) animation.py
