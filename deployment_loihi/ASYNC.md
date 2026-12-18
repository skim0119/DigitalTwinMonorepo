# Asynchronous LIF control on the simulated SpiRob

This offline benchmark sends tension samples at 20 Hz to a simulated neural controller. A 100 Hz motor loop never waits for a reply. The existing 20-link plant advances four 2.5 ms substeps per motor bin. No hardware interface is opened.

From deployment_loihi, run `make async-study DELAY_CSV=/absolute/path/to/direct_latency.csv` with NumPy and a C++17 compiler. Run `python plot_async.py` with NumPy and Matplotlib for tables and figures. Use the 600 fixed20Hz rows of the direct TLS echo test, with sequence starting at 0 and elapsed_from_due_ms measured from each scheduled send. Keep the acquisition order to preserve bursts. The serial trace uses a different sending policy and is excluded.

## What runs where

* The simulated remote side has a 120-cell LIF ring, six integer dual-compartment detectors and the paper's directional E–I circuit. The decoder samples 2,400 ring ticks per turn. The ring has no feedback inputs, so one settled lap can be cached exactly. A message makes the next 250 ms of this cache available by timestamp. The first block is preloaded. Only motion can look ahead.
* The detector sees six simulated tension residuals against a matched free lap, with a 20 ms sensing lag and independent 0.04 N RMS Gaussian noise. It uses the numerical dual network's 28 cN deadband and four-message blanking. Each message advances the E–I circuit five 10 ms steps with its current residual held and one initial spike vector. This trajectory segment depends only on the current and earlier inputs. The receiver indexes the returned segment by its age.
* Replies are delivered in order on the first motor tick after the recorded delay plus assumed processing time. Reject packets older than 100 ms and use the newest valid one. If its five-bin correction ends before the next one arrives, decay the last target with the E–I time constant of 380 ms. At 350 ms set the target to zero. Two local 50 ms motor filters limit payout changes to 60 mm/s. Motion holds at the end of the available segment and catches up at up to two reference bins per motor update.
* Local LIF computes the identical blocks without communication delay. Hold has only a 50 ms motion block and cuts the correction target to zero after 100 ms. Buffered adds motion lookahead alone. Async adds decay. Paced adds a fixed 50 ms feedback playback lag. Async_tail repeats Async with 13 ms instead of 3 ms processing, approximating previous server-only p99 versus median; these are assumptions for the combined circuit. Off uses the undelayed path with reactive feedback disabled.

## Scope

The numerical study uses tendon shortening commands, not the physical arm's mocap and tension PID loop. The estimated free radius is 55 mm with 7.3 mm shortening amplitude for 40 and 20 s laps. The 6 s numerical stress case uses the original 13 mm amplitude and approximately 90 mm radius. The middle sphere is unchanged. The distal center moves to (47,0,229) mm for the smaller circle. All spheres have 14 mm radius. The short stress case is not a speed-only comparison.

This is a latency sensitivity analysis. It assumes ordered, pipelined delivery with one remote state update per input. It does not model rejected inputs at the server, loss, connection resets, clock drift, or execution of the combined circuit on Loihi. The measured network path used small TLS echoes. Buffering is modeled by cache availability, not transport of entire waveforms. A live implementation needs separate watchdog, clock and actuator validation.

## Interpreting results

Each of 24 starts shifts the same 30 s trace by 25 samples and pairs all modes on the same noise realization. Wrap the trace for longer laps. The starts are not independent network recordings. All variants, including exploratory playback lag and processing sensitivity, are reported. Output files go to build/async.

* trials.csv and summary.csv contain individual and group results. Force integral uses the sum of 10 ms bin maxima times bin width, an upper approximation. Tracking RMS measures 3D deviation from the free trajectory. Tip versus local RMS compares synchronized paths directly. Onset is first absolute payout above 0.1 mm minus first contact above 0.01 N. Negative onset means pre-contact actuation. Values are undefined without either event.
* Uncovered time counts bins without feedback aged at most 100 ms, including startup. Held time counts bins behind nominal CPG phase, including catch-up. Neither metric means the motor loop stopped.
* NPZ files contain the zero-offset run. Columns are six tendon tensions (N), peak force (N), three tip coordinates (mm), signed payout (mm), response age (ms, −1 before acquisition), motion bin, cumulative accepted and expired messages, and cumulative uncovered bins.
