build/model.so: model.cpp ../../../deployment_loihi/plant.cpp ../sofa-compliance/controller.cpp ../adaptive-compliance/arm.cpp $(wildcard ../adaptive-compliance/*.h)
	mkdir -p build
	$(CXX) -O3 -std=c++17 -fPIC -shared model.cpp -o $@

build/render.so: ../adaptive-compliance/render.cpp
	mkdir -p build
	$(CXX) -DPRESENTATION_LIGHT -O3 -std=c++17 -fPIC -shared $< -o $@
