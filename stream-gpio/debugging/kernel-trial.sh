#!/bin/bash
# Run on spirob with sudo from the staged debugging directory.
set -euo pipefail
build=$(realpath "${1:?Pass the directory containing the built streamer, overlay and udev rule}")
cd "$(dirname "$0")"
here=$PWD
account=${SUDO_USER:?Run with sudo from the Pi streamer account}
production="spirob-gpio@$account.service"
trial=spirob-hx711-clock-comparison.service
test -x "$build/stream-gpio"
test -s "$build/spirob-hx711.dtbo"
test -r "$build/80-spirob-hx711.rules"
systemctl is-active --quiet "$production"
if systemctl is-active --quiet "$trial" || test -e /proc/device-tree/spirob-hx711-0; then
    echo "Kernel trial or overlay already active" >&2
    exit 1
fi
if ss -xHna | grep -E 'ESTAB.*@spirob-hx711-' >/dev/null; then
    echo "A controller is connected; run the comparison when idle" >&2
    exit 1
fi
if ls /dev/spidev0.* >/dev/null 2>&1 && fuser /dev/spidev0.* >/dev/null 2>&1; then
    echo "SPI0 is in use" >&2
    exit 1
fi
spi_driver=/sys/bus/platform/drivers/spi-bcm2835
spi_device=fe204000.spi
spi_unbound=0
rule=/run/udev/rules.d/80-spirob-hx711-trial.rules
test ! -e "$rule"
rule_installed=0
overlay_loaded=0
restore() {
    systemctl stop "$trial" 2>/dev/null || true
    if (( overlay_loaded )); then
        dtoverlay -r spirob-hx711 || return 1
    fi
    if (( rule_installed )); then
        rm -f "$rule"
        udevadm control --reload-rules
    fi
    if test -e /proc/device-tree/spirob-hx711-0; then
        echo "Overlay still owns the pins; remove it before restarting the legacy reader" >&2
        return 1
    fi
    if (( spi_unbound )) && test -e "/sys/bus/platform/devices/$spi_device" && ! test -e "$spi_driver/$spi_device"; then
        echo "$spi_device" > "$spi_driver/bind"
    fi
    systemctl start "$production"
}
trap restore EXIT
trap 'exit 130' INT TERM
systemctl stop "$production"
if test -e "$spi_driver/$spi_device"; then
    echo "$spi_device" > "$spi_driver/unbind"
    spi_unbound=1
fi
modprobe hx711
install -D -m 0644 "$build/80-spirob-hx711.rules" "$rule"
rule_installed=1
udevadm control --reload-rules
dtoverlay -d "$build" spirob-hx711
overlay_loaded=1
udevadm settle
for motor in {0..5}; do
    dev=(/sys/bus/platform/devices/spirob-hx711-"$motor"/iio:device*)
    test -r "${dev[0]}/in_voltage0_scale_available" || { echo "Missing motor $motor" >&2; exit 1; }
    runuser -u "$account" -- test -w "${dev[0]}/in_voltage_scale"
done
systemd-run --unit="$trial" --uid="$account" --collect "$build/stream-gpio"
sleep 2
systemctl is-active --quiet "$trial"
runuser -u "$account" -- python3 "$here/measure-stream.py" 180 | tee "$here/kernel-final-180.json"
