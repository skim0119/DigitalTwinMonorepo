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
	@echo 'make create-digital-twin  Build and start the local Docker viewer'
	@echo 'make           Build the GPIO streamer and HX711 diagnostic tools'
	@echo 'make sync-data  Download the shared dataset (optional REVISION or RUN)'
	@echo 'make install   Set up the Python environment and install local packages in editable mode'
	@echo 'make setup-pi   Build and install the Pi software, then enable and start its services'
	@echo 'make remove-pi  Stop, disable, and uninstall the Pi services'

install: $(VENV)/bin/python
	"$(VENV)/bin/python" -m pip install -e ./control_core -e ./experiment-runner -e . -r debug/requirements.txt

$(VENV)/bin/python:
	$(PYTHON) -m venv --system-site-packages "$(VENV)"

setup-pi:
	@test -f /boot/firmware/config.txt || { echo "Expected Pi firmware config at /boot/firmware/config.txt" >&2; exit 1; }
	@modprobe -n hx711 || { echo "The running kernel needs the HX711 IIO driver." >&2; exit 1; }
	@command -v dtc >/dev/null || { echo "Missing dtc. Run sudo apt install device-tree-compiler before make setup-pi." >&2; exit 1; }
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

.PHONY: create-digital-twin stop-digital-twin
export TWIN_REVISION = $(shell git rev-parse HEAD)
TWIN_COMPOSE = docker compose -f digital-twin/compose.yaml $(if $(filter cuda%,$(TWIN_DEVICE)),-f digital-twin/gpu.yaml)
create-digital-twin:
	$(TWIN_COMPOSE) up --build --wait
	@echo 'Viewer http://127.0.0.1:8080/   Panel http://127.0.0.1:8010/   Monitor http://127.0.0.1:8020/'

stop-digital-twin:
	$(TWIN_COMPOSE) down
