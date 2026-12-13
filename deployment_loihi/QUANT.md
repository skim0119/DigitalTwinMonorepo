# Loihi 1 sensory substitution in the simulated SpiRob

The six sensory membrane updates, threshold tests and resets ran on Loihi 1.
The laptop handled the gauge residual, 0.09 N deadband, four-bin post-spike
input blanking, coincidence gate, directional E–I circuit, spiking CPG,
motor filters and rigid-link mechanics. No physical motors were connected.
This tests a partial deployment through the existing recurrent_lif API.
It cannot estimate the effects of quantizing the CPG or E–I synapses.

Each trial starts with one free warm-up cycle. The simulated arm advances
four 2.5 ms steps per request under the end-of-bin command. Contact force
is the maximum over each bin. The arm sees a stationary 14 mm radius
sphere or a clear path. The six residuals use the same two-bin delay,
clear reference and Gaussian noise (0.04 N SD, NumPy seed 29134 plus
the reported index) in paired trials. Each controller receives its own
arm's feedback. Float substitution reproduces the original local mode 23
sample for sample, checked before hardware runs.

## Mapping

Use alternate signs in consecutive differential pairs so the mandatory
same-sign ring targets unused cells. Use unit recurrent and inhibitory
weights, identity input weights, unfiltered signed outputs and one tick
per request. Reject outputs outside the expected binary alphabet.
Send 24 zero ticks between trials. Scale by 12800 counts/N and round to
nearest, saturating at 4095, above the 2048 threshold. The software integer
prediction uses floor(2458 V / 4096) plus this drive and fires above 2048.
Float uses 0.6 retention and fires at or above 0.16 N. One input count
is 78.125 microNewtons. The integer model predicts output spikes only.
No internal voltages were read back.

## Reproduction

Use the laptop environment and tunnel in README.md, plus the SSH alias
`loihi` for a read-only clock offset measurement. Run from deployment_loihi.
Use an idle board. The client restores the previous network definition and
configuration, leaving the network loaded. Previous neural state is lost.

```sh
mkdir -p build
c++ -std=c++17 -O3 -fPIC -shared plant.cpp -o build/plant.so
python quant.py --scan
python quant.py --chip
python quant.py --challenge --chip
python replay_quant.py STANDARD_DIR CHALLENGE_DIR
python plot_quant.py CHALLENGE_DIR
```

Use the printed trial directories. Plotting requires matplotlib and Times
New Roman. Dotted lines mark the first sensory mismatch. The JSON reports
retain the server recording names. Raw paired arrays are local under build.

## Results, 12 December 2026

Across 200 seeds at each contact location, the software integer model
changed the raster in 25/400 paired trials and the tip trajectory in 4/400.
On hardware the default seed matched float in all 10800 channel-bins
across middle, distal and clear. Peaks were 1.91225, 0.51014 and 0 N.
We selected three sensitive cases by largest predicted within-trial
force difference at each location and largest tip difference overall.
These are stress tests. They cannot estimate an occurrence rate.

| Site and seed index | Float peak N | Chip peak N | Max absolute force difference N | Max tip separation mm | Changed channel-bins, identical input / closed loop |
|---|---:|---:|---:|---:|---:|
| Middle 42 | 1.92834 | 1.90145 | 0.09451 | 3.183 | 1 / 293 |
| Distal 93 | 0.52780 | 0.52163 | 0.05248 | 1.952 | 36 / 118 |
| Middle 157 | 1.93071 | 1.92780 | 0.03833 | 3.372 | 2 / 494 |

Identical input replays the board trial's residuals through float sensory
cells with their own refractory history. A near-threshold decision can
change coincidence, payout and subsequent gauge readings. All six chip
runs matched the integer prediction in every channel-bin. These cases
bound neither other contacts nor deployment of the remaining circuit.

Both hardware sessions accepted all 1848 requests including flush ticks.
Median client times were 11.95 and 11.50 ms, with maxima of 402 and 325 ms.
The server counted 29 and 32 deadline misses. The simulation waited for
every reply. Hardware timing did not advance the simulated clock.
