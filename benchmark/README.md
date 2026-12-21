# Timing benchmarks

[ROS 2](../ros2/README.md) and [stream-mocap](../stream-mocap/README.md)
deliver the same VRPN poses to separate Python processes. The ROS subscriber
uses the sensor QoS used by the [experiment runner](../experiment-runner/README.md).
The benchmark never commands motors or restarts services.

## Compare pose delivery on the Pi

With Motive streaming a visible `arm_tip`, run from the Pi checkout.

```bash
make setup-ros2
make benchmark-mocap
```

The default run measures five minutes after a three-second warmup.
To select another body, duration in seconds, or spike threshold in milliseconds, use

```bash
make benchmark-mocap BENCHMARK_ARGS="--body arm_base --duration 600 --threshold-ms 50"
```

The host comes from the installed VRPN configuration. Use `--host` to override
it for one run. Run one benchmark at a time. It starts a temporary publisher on
localhost ROS domain 93 under `/spirob_benchmark`. An existing mocap service
can keep running. Keep background load consistent across trials.

## Read the results

The bridge timestamps each frame **after VRPN polling**. The two receivers
timestamp it after decoding pose values for Python. Exact bridge timestamps
pair frames. The bridge alternates send order to expose serialization bias.

| Metric | Interpretation |
| --- | --- |
| Delivery (ms) | Time from the Pi bridge timestamp to usable Python pose values. Includes scheduling. |
| Late | Deliveries at or above the threshold, initially 100 ms. |
| Long gaps | Intervals between valid poses at or above the threshold, measured on a monotonic clock. A stall at the end appears separately in `trailing_gap_ms`. |
| Observed bridge gaps | Spacing of bridge timestamps seen by either receiver. A shared gap can reflect tracking loss, polling, scheduling or loss on both paths. |
| Median ROS minus stream | Positive means stream arrived earlier on matched frames. Check both send orders. |
| Stream only / ROS only | Valid poses observed by just one reader. Sequence skips can also include frames missing the selected body. |

Compare p99, maximum, late count and unmatched frames together. A fast receiver
that misses updates may be unsuitable for recording. The test isolates delivery
on the Pi. It cannot measure camera exposure to VRPN delay or predict the CPU
savings of shutting down ROS entirely. Avoid stepping the Pi clock during a run.

Each session writes settings, raw timestamps (including warmup and drain),
and a JSON summary under `data/staging/<session>/` on the Pi. The summary
includes the measurement bounds and p50, p95, p99, p99.9 and maximum.
Once the run closes, archive from the development checkout using the printed
session name with `python3 scripts/archive_staging.py <session>`.

Run offline checks with `python3 -m unittest discover -s benchmark`.
The statistics in [timing.py](timing.py) have no ROS dependencies.
