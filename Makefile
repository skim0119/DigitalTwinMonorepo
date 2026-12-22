PYTHON ?= python3
VENV ?= .venv
SPIROB_USER ?= $(shell id -un)

SYSTEMD_DIR := /etc/systemd/system
PI_SERVICES := spirob-gpio spirob-mocap spirob-experiment spirob-debug-board
PI_UNITS := $(addsuffix @$(SPIROB_USER).service,$(PI_SERVICES))
PI_TEMPLATES := $(addprefix systemd/,$(addsuffix @.service,$(PI_SERVICES)))
PI_UNIT_FILES := $(addprefix $(SYSTEMD_DIR)/,$(notdir $(PI_TEMPLATES)))
INSTALLED_PI_UNITS = $(patsubst %@.service,%@$(SPIROB_USER).service,$(notdir $(wildcard $(PI_UNIT_FILES))))

.PHONY: all help install setup-pi remove-pi
all:
	$(MAKE) -C stream-gpio all

help:
	@echo 'make create-digital-twin  Build and start the configured digital twin'
	@echo 'make stop-digital-twin    Stop the digital twin'
	@echo 'make digital-twin-logs    Follow digital twin logs'
	@echo 'make           Build the GPIO streamer and HX711 diagnostic tools'
	@echo 'make sync-data  Download the shared dataset (optional REVISION or RUN)'
	@echo 'make install   Set up the Python environment and install local packages in editable mode'
	@echo 'make activate-mocap Switch the three Pi motion capture services while idle'
	@echo 'make setup-mocap Build the standalone VRPN and NatNet receiver'
	@echo 'make benchmark-mocap Compare direct VRPN and NatNet pose timing'
	@echo 'make benchmark-ros2 Compare legacy ROS 2 and direct VRPN delivery'
	@echo 'make setup-ros2 Build the Jazzy motion capture overlay without restarting services'
	@echo 'make setup-pi   Build and install the Pi software, then enable and start its services'
	@echo 'make remove-pi  Stop, disable, and uninstall the Pi services'

install: $(VENV)/bin/python
	"$(VENV)/bin/python" -m pip install -e ./control_core -e ./stream-mocap -e ./experiment-runner -e . -r debug/requirements.txt

$(VENV)/bin/python:
	$(PYTHON) -m venv --system-site-packages "$(VENV)"

.PHONY: setup-ros2
setup-ros2:
	@test -f /opt/ros/jazzy/setup.bash || { echo "Install ROS 2 Jazzy first. See ros2/README.md." >&2; exit 1; }
	# Avoid chaining an older workspace sourced by the login shell.
	cd ros2 && env -i HOME="$$HOME" PATH=/usr/bin:/bin LANG=C.UTF-8 MAKEFLAGS=-j2 \
		bash -ec 'source /opt/ros/jazzy/setup.bash && colcon build --base-paths src --executor sequential --cmake-args -DBUILD_TESTING=OFF'

.PHONY: setup-mocap benchmark-mocap benchmark-ros2
setup-mocap:
	cmake -S stream-mocap -B stream-mocap/build/native -DCMAKE_BUILD_TYPE=Release
	cmake --build stream-mocap/build/native --target stream-mocap --parallel 2

benchmark-mocap:
	@test -x stream-mocap/build/native/stream-mocap || { echo "Run make setup-mocap first." >&2; exit 1; }
	$(PYTHON) benchmark/protocols.py $(BENCHMARK_ARGS)

benchmark-ros2:
	@test -x ros2/install/motion_capture_tracking/lib/motion_capture_tracking/motion_capture_tracking_node || { echo "Run make setup-ros2 first." >&2; exit 1; }
	@bash -ec 'source ros2/install/setup.bash && exec /usr/bin/python3 benchmark/mocap.py "$$@"' -- $(BENCHMARK_ARGS)

# Refresh only the affected services on an already provisioned Pi.
MOCAP_SERVICES := spirob-mocap spirob-experiment spirob-debug-board
MOCAP_UNITS := $(addsuffix @$(SPIROB_USER).service,$(MOCAP_SERVICES))
.PHONY: activate-mocap
activate-mocap:
	@test -x stream-mocap/build/native/stream-mocap || { echo "Run make setup-mocap first." >&2; exit 1; }
	@.venv/bin/python -c "from stream_mocap import Reader, settings; settings()"
	@sudo -v
	@flock -n -E 75 "$$HOME/.spirob-experiment-hardware.lock" $(MAKE) _install-mocap-units || { \
		rc=$$?; if test $$rc = 75; then echo "Rig busy. Wait until the motors are idle." >&2; fi; exit $$rc; }
	@systemctl is-active $(MOCAP_UNITS)

.PHONY: _install-mocap-units
_install-mocap-units:
	sudo install -m 0644 $(addprefix systemd/,$(addsuffix @.service,$(MOCAP_SERVICES))) $(SYSTEMD_DIR)/
	sudo systemctl daemon-reload
	sudo systemctl enable $(MOCAP_UNITS)
	sudo systemctl restart $(MOCAP_UNITS)

setup-pi:
	@test -f /boot/firmware/config.txt || { echo "Expected Pi firmware config at /boot/firmware/config.txt" >&2; exit 1; }
	@modprobe -n hx711 || { echo "The running kernel needs the HX711 IIO driver." >&2; exit 1; }
	@command -v dtc >/dev/null || { echo "Missing dtc. Run sudo apt install device-tree-compiler before make setup-pi." >&2; exit 1; }
	$(MAKE) setup-mocap
	$(MAKE) install VENV=.venv
	$(MAKE) -C stream-gpio stream-gpio spirob-hx711.dtbo
	sudo install -m 0644 stream-gpio/80-spirob-hx711.rules /etc/udev/rules.d/
	sudo install -m 0644 stream-gpio/spirob-hx711.dtbo /boot/firmware/overlays/
	sudo $(PYTHON) scripts/enable_hx711_overlay.py /boot/firmware/config.txt
	sudo udevadm control --reload-rules
	@if test -d /proc/device-tree/spirob-hx711-0; then \
		sudo udevadm trigger --action=add --subsystem-match=iio --attr-match=name=hx711 && sudo udevadm settle; \
	else \
		echo "Reboot when the rig is idle to activate the HX711 overlay (uses SPI0 pins)."; \
	fi
	sudo install -m 0644 $(PI_TEMPLATES) $(SYSTEMD_DIR)/
	sudo systemctl daemon-reload
	sudo systemctl enable $(PI_UNITS)
	sudo systemctl restart $(PI_UNITS)

remove-pi:
	$(if $(INSTALLED_PI_UNITS),sudo systemctl disable --now $(INSTALLED_PI_UNITS))
	sudo rm -f -- $(PI_UNIT_FILES)
	sudo systemctl daemon-reload

# The Hugging Face dataset has its own revision history.
HF_DATASET ?= skim0119/tendon-driven-spirob-kinematic
DATA_DIR ?= data
REVISION ?= main
export HF_DATASET DATA_DIR REVISION RUN

.PHONY: sync-data
sync-data:
	@sh scripts/sync-data.sh

.PHONY: create-digital-twin stop-digital-twin digital-twin-logs
export TWIN_REVISION = $(shell git rev-parse HEAD)
create-digital-twin:
	$(PYTHON) digital-twin/manage.py start

stop-digital-twin:
	$(PYTHON) digital-twin/manage.py stop

digital-twin-logs:
	$(PYTHON) digital-twin/manage.py logs
