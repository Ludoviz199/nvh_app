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
    _apply_xy_limits,
    _x_from_order_result,
)


def _matrix_cells(outs: list[dict]):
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

    return datasets, channels, out_by_cell


def _matrix_grid(figure, datasets, channels, *, colorbar: bool):
    nrows, ncols = len(datasets), len(channels)
    figure.clear()

    # GridSpec: first column holds dataset labels, data grid follows, right column holds colorbar.
    width_ratios = [0.16] + [1.0] * ncols + ([0.05] if colorbar else [])
    height_ratios = [0.12] + [1.0] * nrows
    gs = GridSpec(
        nrows + 1,
        len(width_ratios),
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

    return gs


def _matrix_axes(figure, gs, datasets, channels, out_by_cell):
    shared_axis = None
    last_row = {channel: row for row, dataset in enumerate(datasets)
                for channel in channels if (dataset, channel) in out_by_cell}
    for row, (dataset_id, ds_name) in enumerate(datasets.items()):
        label_ax = figure.add_subplot(gs[row + 1, 0])
        label_ax.axis('off')
        label_ax.text(
            0.5, 0.5, ds_name,
            ha='center', va='center', rotation=90, fontsize=9, fontweight='bold',
        )

        first_in_row = True
        for col, channel_id in enumerate(channels):
            out = out_by_cell.get((dataset_id, channel_id))
            if out is None:
                continue

            ax = figure.add_subplot(gs[row + 1, col + 1], sharex=shared_axis, sharey=shared_axis)
            if shared_axis is None:
                shared_axis = ax

            ax.tick_params(axis="both", labelsize=7, labelleft=first_in_row,
                           labelbottom=row == last_row[channel_id])
            yield ax, out, first_in_row, row == last_row[channel_id]
            first_in_row = False


def plot_stft_matrix_results(figure, outs: list[dict], limits: dict, overlay_text: str) -> str:
    if not outs:
        return ""

    amplitude_labels = {out.get("amplitude_label", "Amplitude") for out in outs}
    if len(amplitude_labels) != 1:
        raise ValueError("Matrix channels must have compatible amplitude units.")
    if len({out.get("y_axis_mode") for out in outs}) != 1:
        raise ValueError("Matrix channels must use the same vertical axis.")

    datasets, channels, out_by_cell = _matrix_cells(outs)
    nrows, ncols = len(datasets), len(channels)
    global_vmin, global_vmax = _compute_color_limits([out["S"] for out in outs], limits)
    norm = Normalize(vmin=global_vmin, vmax=global_vmax)
    if global_vmin is None or global_vmax is None:
        norm.autoscale_None(np.concatenate([np.asarray(out["S"]).ravel() for out in outs]))

    try:
        overlay_orders = _parse_orders_text(overlay_text)
    except ValueError:
        overlay_orders = []

    gs = _matrix_grid(figure, datasets, channels, colorbar=True)
    mesh = None
    shared_axis = None
    frequency_values = []
    vertical_values = []

    for ax, out, show_y, show_x in _matrix_axes(figure, gs, datasets, channels, out_by_cell):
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

        if show_x:
            ax.set_xlabel("Frequency [Hz]", fontsize=8)
        if show_y:
            ax.set_ylabel(out.get("y_axis_label", "Y"), fontsize=8)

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


def plot_curve_matrix_results(figure, outs: list[dict], analysis: str, x_axis_mode: str, limits: dict) -> str:
    if not outs:
        return ""

    order_cut = analysis == "Order Cut"
    series_key = "orders" if order_cut else "bands"
    amplitude_labels = {series["amplitude_label"] for out in outs for series in out[series_key]}
    if len(amplitude_labels) != 1:
        raise ValueError("Matrix channels must have compatible amplitude units.")

    datasets, channels, out_by_cell = _matrix_cells(outs)
    gs = _matrix_grid(figure, datasets, channels, colorbar=False)
    for ax, out, show_y, show_x in _matrix_axes(figure, gs, datasets, channels, out_by_cell):
        for series in out[series_key]:
            if order_cut:
                x, x_label = _x_from_order_result(series, x_axis_mode)
                label = f"{series['order']:g}X"
            else:
                x = series["x_rpm"] if x_axis_mode == "rpm" else series["x_time"]
                x_label = "RPM" if x_axis_mode == "rpm" else "Time [s]"
                label = f"{series['fmin']:g}-{series['fmax']:g} Hz"
            ax.plot(x, series["y"], label=label)
        if show_x:
            ax.set_xlabel(x_label, fontsize=8)
        if show_y:
            ax.set_ylabel(series["amplitude_label"], fontsize=8)
        ax.grid(True)
        ax.legend(fontsize=8)

    _apply_xy_limits(ax, limits)
    figure.suptitle(f"{analysis} matrix compare", fontsize=12)
    return "\n".join([
        f"{analysis} matrix compare completed",
        f"Datasets: {len(datasets)}",
        f"Channels: {len(channels)}",
        f"Plots: {len(outs)}",
    ])
