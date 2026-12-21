"""Timing statistics for timestamped samples from two local receivers."""
import math
from statistics import median


def distribution(values, threshold):
    values = sorted(values)
    if not values:
        return None
    return {**{f"p{p}": round(values[math.ceil(p * len(values) / 100) - 1], 4)
               for p in (50, 95, 99, 99.9)},
            "max": round(values[-1], 4),
            "spikes": sum(v >= threshold for v in values)}


def compare(paths, start, end, threshold):
    # Keep warmup and drain samples to detect stalls at both window edges.
    report = {}
    indexes = {}
    for name, samples in paths.items():
        rows = [r for r in samples if start <= r[0] < end]
        indexes[name] = {stamp: received for _, stamp, received, _ in samples}
        delays = [(received - stamp) / 1e6 for _, stamp, received, _ in rows]
        gaps = [(b[0] - a[0]) / 1e6 for a, b in zip(samples, samples[1:])
                if start <= b[0] < end]
        stamps = [r[1] for r in rows]
        report[name] = dict(frames=len(rows), hz=round(len(rows)*1e9/(end-start), 2),
                            gap_ms=distribution(gaps, threshold),
                            delivery_ms=distribution(delays, threshold),
                            trailing_gap_ms=round((end - (rows[-1][0] if rows else start))/1e6, 3),
                            timestamp_regressions=sum(b <= a for a, b in zip(stamps, stamps[1:])),
                            negative_delays=sum(d < 0 for d in delays))
    a, b = paths["stream"], paths["ros2"]
    stream, ros = indexes["stream"], indexes["ros2"]
    matched = [stamp for t, stamp, _, _ in a if start <= t < end and stamp in ros]
    delta = [(ros[s] - stream[s])/1e6 for s in matched]
    # The union excludes frames unseen by both clients. Use bridge time
    # for gaps so a slow callback can't masquerade as slow acquisition.
    stamps = sorted({s for rows in paths.values() for t, s, _, _ in rows
                     if start <= t < end})
    report["observed_bridge_gap_ms"] = distribution(
        [(y-x)/1e6 for x, y in zip(stamps, stamps[1:])], threshold)
    order = {s: seq % 2 for _, s, _, seq in a}
    by_order = {}
    for parity, label in enumerate(("ros_sent_first", "stream_sent_first")):
        values = [d for s, d in zip(matched, delta) if order[s] == parity]
        by_order[label] = round(median(values), 4) if values else None
    report["paired"] = dict(
        median_ros_minus_stream_by_order_ms=by_order,
        matched=len(matched),
        stream_only=sum(start <= t < end and s not in ros for t, s, _, _ in a),
        ros2_only=sum(start <= t < end and s not in stream for t, s, _, _ in b),
        stream_sequence_skips=sum(max(0, y[3]-x[3]-1) for x, y in zip(a, a[1:])
                                  if start <= y[0] < end),
        median_ros_minus_stream_ms=round(median(delta), 4) if delta else None,
        stream_first=sum(d > 0 for d in delta))
    return report
