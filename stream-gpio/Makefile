CXXFLAGS ?= -O2 -Wall -Wextra

.PHONY: all clean
all: stream-gpio hx711-test

stream-gpio: stream.cpp hx711.cpp gpio.hpp hx711.hpp spike-estimate.hpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 $(LDFLAGS) -pthread -o $@ $(filter %.cpp,$^) $(LDLIBS)

spirob-hx711.dtbo: spirob-hx711.dts
	dtc -@ -I dts -O dtb -o $@ $<

hx711-test: hx711-test.cpp hx711.cpp gpio.hpp hx711.hpp spike-estimate.hpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 $(LDFLAGS) -pthread -o $@ $(filter %.cpp,$^) $(LDLIBS)

clean:
	rm -f stream-gpio hx711-test spirob-hx711.dtbo

.PHONY: test-spikes
test-spikes: spike-estimate-test.cpp spike-estimate.hpp
	@set -e; tmp=$$(mktemp -d); trap 'rm -f "$$tmp/test"; rmdir "$$tmp"' EXIT; \
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -UNDEBUG -o "$$tmp/test" $<; "$$tmp/test"
