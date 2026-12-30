from __future__ import annotations

import numpy as np


def plot_speed_preview(figure, speed: dict, config: dict) -> None:
    """Show the native trace and the RPM samples actually used by the analyses."""
    source = speed["source"]
    start = config["time_window"]["start_s"]
    end = config["time_window"]["end_s"]
    is_ttl = speed["mode"] == "ttl_pulse"
    figure.clear()
    ax = figure.add_subplot(211 if is_ttl else 111)
    if is_ttl:
        source_label = "RPM from TTL pulses"
    else:
        source_label = f"Input RPM ({source['fs_in']:g} Hz)"
    ax.plot(source["time"], source["samples"], color="0.6", label=source_label)
    ax.plot(
        speed["time_uniform"], speed["samples_uniform"],
        label=f"Analysis RPM ({speed['fs']:g} Hz)", color="tab:blue",
    )
    ax.axvline(start, color="green", linestyle="--", label="Start")
    ax.axvline(end, color="red", linestyle="--", label="End")
    ax.set(xlabel="Time [s]", ylabel="RPM", title="Speed vs time")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")

    if is_ttl:
        # Zoom in on a few periods so individual edges remain visible.
        index = np.searchsorted(source["time"], start)
        detail_end = min(end, source["time"][min(index + 5, len(source["time"]) - 1)])
        times = source["input_time"]
        first = np.searchsorted(times, start)
        last = np.searchsorted(times, detail_end, side="right")
        threshold = config["speed_source"]["ttl_threshold"]
        ttl = figure.add_subplot(212)
        ttl.step(times[first:last], source["input_samples"][first:last], where="post")
        ttl.axhline(threshold, color="tab:red", linestyle="--", label=f"Threshold {threshold:g}")
        ttl.set(xlabel="Time [s]", ylabel="Amplitude", title=f"TTL input ({source['fs_in']:g} Hz)")
        ttl.grid(True, alpha=0.3)
        ttl.legend(fontsize=8)
