from __future__ import annotations

from app.workflows.analysis_input_builder import build_analysis_inputs
from app.workflows.order_cut import order_cut_acc, order_cut_mic_dba


def parse_orders(text: str) -> list[float]:
    parts = text.replace(";", ",").split(",")
    orders = []

    for part in parts:
        part = part.strip()
        if not part:
            continue
        orders.append(float(part))

    if not orders:
        raise ValueError("No valid orders provided.")

    return orders


def run_order_cuts_for_channel(
    dataset: dict,
    dataset_cfg: dict,
    channel_type: str,
    channel_index: int,
    orders: list[float],
    bandwidth_order: float,
) -> dict:
    inputs = build_analysis_inputs(dataset, dataset_cfg)

    channels = inputs[channel_type]
    ch = channels[channel_index]
    proc = inputs["processing"]

    fs = proc["target_fs"]
    n_window = int(round(proc["dt"] * fs))
    n_overlap = int(round(n_window * proc["overlap"]))

    results = []

    for order in orders:
        if channel_type == "mic":
            out = order_cut_mic_dba(
                x=ch["samples_uniform"],
                fs=fs,
                n_window=n_window,
                n_overlap=n_overlap,
                rpm=inputs["speed"]["samples_uniform"],
                order=order,
                bandwidth_order=bandwidth_order,
                time=ch["time_uniform"],
            )
            y = out["oc_vector_dba"]
        else:
            out = order_cut_acc(
                x=ch["samples_uniform"],
                fs=fs,
                n_window=n_window,
                n_overlap=n_overlap,
                rpm=inputs["speed"]["samples_uniform"],
                order=order,
                bandwidth_order=bandwidth_order,
                time=ch["time_uniform"],
                unit=ch["unit"],
            )
            y = out["oc_vector"]

        results.append(
            {
                "order": order,
                "x_rpm": out["rpm_vector"],
                "x_time": out["time_vector"],
                "y": y,
                "amplitude_label": out["amplitude_label"],
                "scaling": out["scaling"],
            }
        )

    return {
        "channel_info": {
            "signal_key": ch["signal_key"],
            "name": ch["name"],
            "unit": ch["unit"],
            "group": ch.get("group"),
            "axis": ch.get("axis"),
            "channel_type": channel_type,
            "channel_index": channel_index,
        },
        "orders": results,
    }


def run_order_cuts_for_all_channels(
    dataset: dict,
    dataset_cfg: dict,
    channel_type: str,
    orders: list[float],
    bandwidth_order: float,
) -> list[dict]:
    inputs = build_analysis_inputs(dataset, dataset_cfg)

    channels = inputs[channel_type]
    outputs = []

    for idx in range(len(channels)):
        outputs.append(
            run_order_cuts_for_channel(
                dataset=dataset,
                dataset_cfg=dataset_cfg,
                channel_type=channel_type,
                channel_index=idx,
                orders=orders,
                bandwidth_order=bandwidth_order,
            )
        )

    return outputs