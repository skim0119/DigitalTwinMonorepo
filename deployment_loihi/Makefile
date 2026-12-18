PYTHON ?= .venv/bin/python
STUDY = ../numeric-rigidlink/research/adaptive-compliance
.PHONY: arm check-server clients
build/plant.so: plant.cpp ../numeric-rigidlink/research/sofa-compliance/controller.cpp $(STUDY)/arm.cpp $(wildcard $(STUDY)/*.h)
	mkdir -p build
	$(CXX) -O3 -std=c++17 -shared -fPIC plant.cpp -o $@
arm: build/plant.so
	$(PYTHON) arm_client.py
check-server: build/plant.so
	$(PYTHON) -m unittest -v test_remote_arm
clients:
	scp loihi:~/github/kapohobay-server/loihi_client.py loihi:~/github/kapohobay-server/loihi_protocol.py .

build/async/arm.so: async_arm.cpp plant.cpp ../numeric-rigidlink/research/sofa-compliance/controller.cpp $(STUDY)/arm.cpp $(wildcard $(STUDY)/*.h)
	mkdir -p build/async
	$(CXX) -O3 -std=c++17 -shared -fPIC async_arm.cpp -o $@

.PHONY: async-study
async-study: build/async/arm.so
	$(PYTHON) -m unittest test_async_study
	$(PYTHON) async_study.py "$(DELAY_CSV)"
