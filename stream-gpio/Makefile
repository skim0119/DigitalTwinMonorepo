CXXFLAGS ?= -O2 -Wall -Wextra

stream-gpio: stream.cpp hx711.cpp gpio.hpp hx711.hpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 $(LDFLAGS) -pthread -o $@ $(filter %.cpp,$^) $(LDLIBS)
		# CPPFLAGS="-I$(brew --prefix boost)/include"  # For mac, brew installed boost link

spirob-hx711.dtbo: spirob-hx711.dts
	dtc -@ -I dts -O dtb -o $@ $<

.PHONY: clean testsuite
testsuite: hx711-test

hx711-test: hx711-test.cpp hx711.cpp gpio.hpp hx711.hpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 $(LDFLAGS) -pthread -o $@ $(filter %.cpp,$^) $(LDLIBS)

clean:
	rm -f stream-gpio hx711-test spirob-hx711.dtbo
