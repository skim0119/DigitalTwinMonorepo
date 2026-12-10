"""Enable the SpiRob HX711 overlay in a Raspberry Pi firmware config.txt."""
import fcntl
import sys
from pathlib import Path


def enable_overlay(path):
    directive = "dtoverlay=spirob-hx711"
    with path.open("r+", newline="") as config:
        fcntl.flock(config, fcntl.LOCK_EX)
        lines = config.readlines()
        section = "[all]"  # Firmware settings before the first filter are global.
        for line in lines:
            setting = line.partition("#")[0].strip()
            if setting.startswith("[") and setting.endswith("]"):
                section = setting
            elif section in ("[all]", "[pi4]") and setting == directive:
                return

        newline = "\r\n" if lines and lines[-1].endswith("\r\n") else "\n"
        if lines and not lines[-1].endswith(("\r", "\n")):
            config.write(newline)
        if section != "[all]":
            config.write("[all]" + newline)
        config.write(directive + newline)


if __name__ == "__main__":
    enable_overlay(Path(sys.argv[1]))
