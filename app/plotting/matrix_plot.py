from __future__ import annotations

from collections import Counter

import numpy as np
from matplotlib.colors import Normalize
from matplotlib.gridspec import GridSpec

from app.plotting.results_plots import (
    _apply_stft_axis_limits,
    _compute_color_limits,
    _overlay_orders,
    _parse_orders_text,
)


def plot_stft_matrix_results(figure, outs: list[dict], limits: dict, overlay_text: str) -> str:
    if not outs:
        return ""

    amplitude_labels = {out.get("amplitude_label", "Amplitude") for out in outs}
    if len(amplitude_labels) != 1:
        raise ValueError("Matrix channels must have compatible amplitude units.")
    if len({out.get("y_axis_mode") for out in outs}) != 1:
        raise ValueError("Matrix channels must use the same vertical axis.")

    datasets = {}
    channels = {}
    out_by_cell = {}
    occurrences = Counter()
    for out in outs:
        name = out.get("dataset_name", "dataset")
        dataset_id = out.get("dataset_id", name)
        datasets[dataset_id] = name

        channel = out["channel_info"]
        group = channel.get("group") or channel["signal_key"]
        axis = channel.get("axis") or ""
        sensor = (group, axis)
        occurrences[dataset_id, sensor] += 1
        occurrence = occurrences[dataset_id, sensor]
        channel_id = (*sensor, occurrence)
        label = f"{group} {axis}".strip()
        channels[channel_id] = f"{label} ({occurrence})" if occurrence > 1 else label
        out_by_cell[dataset_id, channel_id] = out

    nrows, ncols = len(datasets), len(channels)
    global_vmin, global_vmax = _compute_color_limits([out["S"] for out in outs], limits)
    norm = Normalize(vmin=global_vmin, vmax=global_vmax)
    if global_vmin is None or global_vmax is None:
        norm.autoscale_None(np.concatenate([np.asarray(out["S"]).ravel() for out in outs]))

    try:
        overlay_orders = _parse_orders_text(overlay_text)
    except ValueError:
        overlay_orders = []

    figure.clear()

    # GridSpec: first column holds dataset labels, data grid follows, right column holds colorbar.
    width_ratios = [0.16] + [1.0] * ncols + [0.05]
    height_ratios = [0.12] + [1.0] * nrows
    gs = GridSpec(
        nrows + 1,
        ncols + 2,
        figure=figure,
        width_ratios=width_ratios,
        height_ratios=height_ratios,
        wspace=0.08,
        hspace=0.12,
    )

    # Column headers.
    for col, ch_label in enumerate(channels.values()):
        header_ax = figure.add_subplot(gs[0, col + 1])
        header_ax.axis('off')
        header_ax.text(0.5, 0.5, ch_label, ha='center', va='center', fontsize=10, fontweight='bold')

    mesh = None
    shared_axis = None
    frequency_values = []
    vertical_values = []

    for row, (dataset_id, ds_name) in enumerate(datasets.items()):
        label_ax = figure.add_subplot(gs[row + 1, 0])
        label_ax.axis('off')
        label_ax.text(
            0.5, 0.5, ds_name,
            ha='center', va='center', rotation=90, fontsize=9, fontweight='bold',
        )

        for col, channel_id in enumerate(channels):
            out = out_by_cell.get((dataset_id, channel_id))
            if out is None:
                continue

            ax = figure.add_subplot(gs[row + 1, col + 1], sharex=shared_axis, sharey=shared_axis)
            if shared_axis is None:
                shared_axis = ax

            f = out['f']
            y_axis = out['y_axis']
            S = out['S']

            mesh = ax.pcolormesh(
                f,
                y_axis,
                S,
                shading='auto',
                cmap='jet',
                norm=norm,
            )

            bounds = mesh.get_datalim(ax.transData)
            frequency_values.extend(bounds.intervalx)
            vertical_values.extend(bounds.intervaly)
            _overlay_orders(ax, out, y_axis, overlay_orders, linewidth=1.0)

            # Minimal tick labels to keep the matrix readable.
            if any((later, channel_id) in out_by_cell for later in list(datasets)[row + 1:]):
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel('Frequency [Hz]', fontsize=8)

            if any((dataset_id, earlier) in out_by_cell for earlier in list(channels)[:col]):
                ax.tick_params(labelleft=False)
            else:
                ax.set_ylabel(out.get('y_axis_label', 'Y'), fontsize=8)

            ax.tick_params(axis='both', labelsize=7)

    limits = {
        key: limits.get(key) if limits.get(key) is not None else bound
        for key, bound in (
            ("freq_min", min(frequency_values)), ("freq_max", max(frequency_values)),
            ("rpm_min", min(vertical_values)), ("rpm_max", max(vertical_values)),
        )
    }
    _apply_stft_axis_limits(shared_axis, frequency_values, vertical_values, limits)

    if mesh is not None:
        cax = figure.add_subplot(gs[1:, -1])
        cbar = figure.colorbar(mesh, cax=cax)
        cbar.set_label(outs[0].get('amplitude_label', 'Amplitude'))

    figure.suptitle('STFT matrix compare', fontsize=12)
    # Avoid tight_layout here: GridSpec already controls the matrix geometry.

    return '\n'.join([
        'STFT matrix compare completed',
        f'Datasets: {nrows}',
        f'Channels: {ncols}',
        f'Plots: {len(outs)}',
    ])
