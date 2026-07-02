from __future__ import annotations

from app.workflows.analysis_input_builder import build_analysis_inputs
from app.workflows.order_cut_runner import run_order_cuts_for_channel


def find_matching_channel_index(
    dataset: dict,
    dataset_cfg: dict,
    channel_type: str,
    group: str,
    axis: str,
) -> int | None:
    inputs = build_analysis_inputs(dataset, dataset_cfg)

    if channel_type not in {"acc", "mic", "other"}:
        raise ValueError("channel_type must be 'acc', 'mic' or 'other'.")

    channels = inputs[channel_type]

    for idx, ch in enumerate(channels):
        if (ch.get("group") or "") == group and (ch.get("axis") or "") == axis:
            return idx

    return None


def run_compare_order_cut(
    datasets: list[dict],
    analysis_config: dict,
    channel_type: str,
    reference_channel_index: int,
    orders: list[float],
    bandwidth_order: float,
) -> list[dict]:
    if not datasets:
        raise ValueError("No datasets available.")

    ref_ds = datasets[0]
    ref_cfg = analysis_config.get(ref_ds["id"])
    if ref_cfg is None:
        raise ValueError("Reference dataset has no analysis config.")

    ref_inputs = build_analysis_inputs(ref_ds, ref_cfg)
    ref_channels = ref_inputs[channel_type]

    if not (0 <= reference_channel_index < len(ref_channels)):
        raise IndexError("Reference channel index out of range.")

    ref_ch = ref_channels[reference_channel_index]
    ref_group = ref_ch.get("group") or ""
    ref_axis = ref_ch.get("axis") or ""

    outputs = []

    for ds in datasets:
        cfg = analysis_config.get(ds["id"])
        if cfg is None:
            continue

        idx = find_matching_channel_index(
            dataset=ds,
            dataset_cfg=cfg,
            channel_type=channel_type,
            group=ref_group,
            axis=ref_axis,
        )

        if idx is None:
            continue

        out = run_order_cuts_for_channel(
            dataset=ds,
            dataset_cfg=cfg,
            channel_type=channel_type,
            channel_index=idx,
            orders=orders,
            bandwidth_order=bandwidth_order,
        )

        out["dataset_name"] = ds["name"]
        outputs.append(out)

    return outputs