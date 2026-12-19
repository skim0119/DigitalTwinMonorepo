PYTHON ?= python3
DATA := $(abspath ../../../data/adaptive-compliance)
OUT := $(DATA)/working/numerical
RUN = cd "$(OUT)" && PYTHONPATH="$(CURDIR)" $(PYTHON)
.PHONY: all studies figures movies verify prepare
all: $(OUT)/build/model.so $(OUT)/build/render.so
prepare:
	mkdir -p "$(OUT)/build"
	cp "$(DATA)/models/taper_arm_geometry_joint.csv" "$(OUT)/"
$(OUT)/build/model.so: model.cpp $(wildcard plant/*.cpp plant/*.h) | prepare
	$(CXX) -O3 -std=c++17 -fPIC -shared model.cpp -o "$@"
$(OUT)/build/render.so: plant/render.cpp | prepare
	$(CXX) -DPRESENTATION_LIGHT -O3 -std=c++17 -fPIC -shared $< -o "$@"
studies: all
	$(RUN) "$(CURDIR)/study.py"
	$(RUN) "$(CURDIR)/calibration.py"
	$(RUN) "$(CURDIR)/demo.py"
	$(RUN) "$(CURDIR)/relocation.py"
	$(RUN) "$(CURDIR)/cluster.py"
verify: studies
	$(RUN) "$(CURDIR)/verify.py"
	$(RUN) "$(CURDIR)/check_relocation.py"
	$(RUN) "$(CURDIR)/report.py"
	$(RUN) "$(CURDIR)/relocation_stats.py"
	@for f in trials calibration relocation cluster sites pairs; do cmp "$(OUT)/$$f.csv" "$(DATA)/simulation/reference/$$f.csv" || exit 1; done
figures: studies
	$(RUN) "$(CURDIR)/plots.py"
	$(RUN) "$(CURDIR)/relocation_plot.py"
movies: figures
	$(RUN) "$(CURDIR)/movie.py"
	$(RUN) "$(CURDIR)/synapses.py"
	$(RUN) "$(CURDIR)/synapses.py" --failure
