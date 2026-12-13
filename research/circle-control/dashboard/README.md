# SpiRob circle monitor

Run `python3 research/circle-control/dashboard/monitor.py` on the laptop and open http://127.0.0.1:8766/. Requires Python 3.9+ and a working noninteractive SSH alias named `spirob`. To replay one local recording without SSH, add `--file path/to/trial.jsonl`. Stop the laptop server with Ctrl+C.

The monitor reads the most recently modified marker JSONL in ~/marker-pilot on the Pi and switches to new runs automatically. It has no motor controls. Browser updates poll at 10 Hz during motion. Log buffering, SSH and rendering introduce latency. Log age uses file modification time. Pose age refers to the logged sample. Do not use the display as a stop control.

The orange target is reconstructed from the logged circular phase and geometry. Legacy logs without geometry assume 35 mm and a +X start. The purple comparison advances continuously from acquisition at the nominal period. XY error is distance to the current target before compensation. Radial error is signed distance from the reference circle. Target speed is phase change times radius over approximately 0.5 seconds. Tip speed uses horizontal displacement over approximately 0.2 seconds. First hold jumps one second into the first unchanged phase after acquisition. Plot times are seconds from trial start. The lap clock excludes acquisition.

T1 through T6 follow native command array order. Bars show gauge load and marks show commanded tension in kgf. They do not measure motor travel or obstacle force. The comparison assumes the progress controller's 16 mm slowdown threshold, 15 degree lead limit and 1.25 kgf command cap. The exact internal lead state, velocity forecast and closure anchor are not in older logs.
