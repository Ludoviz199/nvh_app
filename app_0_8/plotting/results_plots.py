from __future__ import annotations

import numpy as np
from matplotlib.gridspec import GridSpec


def _parse_orders_text(text: str) -> list[float]:
    orders: list[float] = []
    for part in text.replace(';', ',').split(','):
        part = part.strip()
        if not part:
            continue
        orders.append(float(part))
    return orders


def _order_gray_colors(n: int):
    n = max(int(n), 1)
    gray_levels = np.linspace(0.1, 0.8, n)
    return [(float(g), float(g), float(g)) for g in gray_levels]


def _compute_color_limits(arrays: list[np.ndarray], limits: dict) -> tuple[float | None, float | None]:
    mode = limits.get('color_mode', 'full')

    if mode == 'manual':
        return limits.get('amp_min'), limits.get('amp_max')

    all_values = np.concatenate([np.asarray(a).ravel() for a in arrays])

    if mode == 'p99':
        return float(np.nanpercentile(all_values, 1)), float(np.nanpercentile(all_values, 99))

    return float(np.nanmin(all_values)), float(np.nanmax(all_values))


def _apply_stft_axis_limits(ax, f, y_axis, limits: dict) -> None:
    if limits.get('freq_min') is not None or limits.get('freq_max') is not None:
        ax.set_xlim(
            left=limits['freq_min'] if limits.get('freq_min') is not None else np.nanmin(f),
            right=limits['freq_max'] if limits.get('freq_max') is not None else np.nanmax(f),
        )

    if limits.get('rpm_min') is not None or limits.get('rpm_max') is not None:
        ax.set_ylim(
            bottom=limits['rpm_min'] if limits.get('rpm_min') is not None else np.nanmin(y_axis),
            top=limits['rpm_max'] if limits.get('rpm_max') is not None else np.nanmax(y_axis),
        )


def _overlay_orders(ax, out: dict, y_axis: np.ndarray, overlay_orders: list[float], linewidth: float = 1.3) -> None:
    if not overlay_orders:
        return

    order_colors = _order_gray_colors(len(overlay_orders))

    if out.get('y_axis_mode') == 'rpm':
        rpm_for_overlay = y_axis
        for i_order, order in enumerate(overlay_orders):
            freq_line = order * rpm_for_overlay / 60.0
            ax.plot(
                freq_line,
                rpm_for_overlay,
                linestyle='--',
                linewidth=linewidth,
                color=order_colors[i_order % len(order_colors)],
                label=f'{order:g}X',
            )

    elif out.get('y_axis_mode') == 'time':
        rpm_for_overlay = out.get('rpm_stft')
        t_for_overlay = out.get('t_stft')
        if rpm_for_overlay is None or t_for_overlay is None:
            return

        for i_order, order in enumerate(overlay_orders):
            freq_line = order * rpm_for_overlay / 60.0
            ax.plot(
                freq_line,
                t_for_overlay,
                linestyle='--',
                linewidth=linewidth,
                color=order_colors[i_order % len(order_colors)],
                label=f'{order:g}X',
            )

    ax.legend(fontsize=8)


def plot_stft_results(figure, canvas, info_widget, outs: list[dict], limits: dict, overlay_text: str, status_callback=None) -> None:
    figure.clear()

    n = len(outs)
    ncols = 1 if n == 1 else 2 if n <= 4 else 3
    nrows = int(np.ceil(n / ncols))

    try:
        overlay_orders = _parse_orders_text(overlay_text)
    except Exception:
        overlay_orders = []

    axes = []
    for i, out in enumerate(outs):
        ax = figure.add_subplot(nrows, ncols, i + 1)
        axes.append(ax)

        f = out['f']
        y_axis = out['y_axis']
        S = out['S']
        ch = out['channel_info']

        vmin, vmax = _compute_color_limits([S], limits)

        mesh = ax.pcolormesh(f, y_axis, S, shading='auto', cmap='jet', vmin=vmin, vmax=vmax)
        ax.set_title(f"{ch['signal_key']} | {ch['name']}")
        ax.set_ylabel(out.get('y_axis_label', 'Y'))
        _apply_stft_axis_limits(ax, f, y_axis, limits)

        cbar = figure.colorbar(mesh, ax=ax)
        cbar.set_label(out.get('amplitude_label', 'Amplitude'))

        _overlay_orders(ax, out, y_axis, overlay_orders, linewidth=1.3)

    if axes:
        axes[-1].set_xlabel('Frequency [Hz]')

    figure.tight_layout()
    canvas.draw()

    lines = ['STFT completed', f'Channels plotted: {n}', '']
    for out in outs:
        ch = out['channel_info']
        S = out['S']
        lines.extend([
            f"Signal key: {ch['signal_key']}",
            f"Name: {ch['name']}",
            f"Type: {ch['channel_type']}",
            f"Unit: {ch['unit']}",
            f"Group: {ch['group']}",
            f"Axis: {ch['axis']}",
            f"Scaling: {out.get('scaling')}",
            f"Y axis: {out.get('y_axis_label')}",
            f"Amplitude label: {out.get('amplitude_label')}",
            f"STFT shape: {S.shape}",
            '',
        ])

    info_widget.setPlainText('\n'.join(lines))
    if status_callback:
        status_callback('STFT completed')


def plot_compare_stft_results(figure, canvas, info_widget, outs: list[dict], limits: dict, overlay_text: str, status_callback=None) -> None:
    figure.clear()

    n = len(outs)
    ncols = 1 if n == 1 else 2 if n <= 4 else 3
    nrows = int(np.ceil(n / ncols))

    first_ch = outs[0]['channel_info']
    compare_title = f"{first_ch.get('group') or 'group'} {first_ch.get('axis') or ''}".strip()

    global_vmin, global_vmax = _compute_color_limits([out['S'] for out in outs], limits)

    try:
        overlay_orders = _parse_orders_text(overlay_text)
    except Exception:
        overlay_orders = []

    for i, out in enumerate(outs):
        ax = figure.add_subplot(nrows, ncols, i + 1)

        f = out['f']
        y_axis = out['y_axis']
        S = out['S']
        dataset_name = out.get('dataset_name', 'dataset')

        mesh = ax.pcolormesh(
            f,
            y_axis,
            S,
            shading='auto',
            cmap='jet',
            vmin=global_vmin,
            vmax=global_vmax,
        )

        ax.set_title(dataset_name)
        ax.set_xlabel('Frequency [Hz]')
        ax.set_ylabel(out.get('y_axis_label', 'Y'))
        _apply_stft_axis_limits(ax, f, y_axis, limits)
        _overlay_orders(ax, out, y_axis, overlay_orders, linewidth=1.3)

        cbar = figure.colorbar(mesh, ax=ax)
        cbar.set_label(out.get('amplitude_label', 'Amplitude'))

    figure.suptitle(f'Compare STFT - {compare_title}')
    figure.tight_layout()
    canvas.draw()

    info_widget.setPlainText('\n'.join([
        'Compare STFT completed',
        f'Datasets compared: {len(outs)}',
        f'Channel: {compare_title}',
    ]))
    if status_callback:
        status_callback('Compare STFT completed')


def _x_from_order_result(order_result: dict, x_axis_mode: str):
    if x_axis_mode == 'time':
        return order_result['x_time'], 'Time [s]'
    if x_axis_mode == 'frequency':
        return order_result['order'] * order_result['x_rpm'] / 60.0, 'Frequency [Hz]'
    return order_result['x_rpm'], 'RPM'


def plot_order_cut_results(figure, canvas, info_widget, outs: list[dict], x_axis_mode: str, limits: dict, status_callback=None) -> None:
    figure.clear()

    n = len(outs)
    ncols = 1 if n == 1 else 2 if n <= 4 else 3
    nrows = int(np.ceil(n / ncols))

    x_label = 'RPM' if x_axis_mode == 'rpm' else 'Time [s]' if x_axis_mode == 'time' else 'Frequency [Hz]'
    amplitude_label = 'Amplitude'

    for i, out in enumerate(outs):
        ch = out['channel_info']
        ax = figure.add_subplot(nrows, ncols, i + 1)

        for order_result in out['orders']:
            x, _ = _x_from_order_result(order_result, x_axis_mode)
            y = order_result['y']
            amplitude_label = order_result['amplitude_label']
            ax.plot(x, y, label=f"{order_result['order']:g}X")

        ax.set_title(f"{ch['signal_key']} | {ch['name']}")
        ax.set_xlabel(x_label)
        ax.set_ylabel(amplitude_label)
        ax.grid(True)
        ax.legend(fontsize=8)
        _apply_xy_limits(ax, limits)

    figure.tight_layout()
    canvas.draw()

    lines = ['Order cut completed', f'Channels plotted: {len(outs)}', f'X axis: {x_label}', '']
    for out in outs:
        ch = out['channel_info']
        lines.extend([
            f"Signal key: {ch['signal_key']}",
            f"Name: {ch['name']}",
            f"Type: {ch['channel_type']}",
            f"Unit: {ch['unit']}",
            f"Group: {ch['group']}",
            f"Axis: {ch['axis']}",
            'Orders:',
        ])
        for order_result in out['orders']:
            lines.append(f"- {order_result['order']:g}X | points={len(order_result['y'])} | scaling={order_result['scaling']}")
        lines.append('')

    info_widget.setPlainText('\n'.join(lines))
    if status_callback:
        status_callback('Order cut completed')


def _apply_xy_limits(ax, limits: dict) -> None:
    if limits.get('x_min') is not None or limits.get('x_max') is not None:
        ax.set_xlim(
            left=limits['x_min'] if limits.get('x_min') is not None else None,
            right=limits['x_max'] if limits.get('x_max') is not None else None,
        )
    if limits.get('y_min') is not None or limits.get('y_max') is not None:
        ax.set_ylim(
            bottom=limits['y_min'] if limits.get('y_min') is not None else None,
            top=limits['y_max'] if limits.get('y_max') is not None else None,
        )


def plot_compare_order_cut_results(figure, canvas, info_widget, outs: list[dict], x_axis_mode: str, limits: dict, status_callback=None) -> None:
    figure.clear()
    ax = figure.add_subplot(111)

    x_label = 'RPM' if x_axis_mode == 'rpm' else 'Time [s]' if x_axis_mode == 'time' else 'Frequency [Hz]'
    amplitude_label = 'Amplitude'

    for out in outs:
        dataset_name = out.get('dataset_name', 'dataset')
        for order_result in out['orders']:
            x, _ = _x_from_order_result(order_result, x_axis_mode)
            y = order_result['y']
            amplitude_label = order_result['amplitude_label']
            ax.plot(x, y, label=f"{dataset_name} - {order_result['order']:g}X")

    first_ch = outs[0]['channel_info']
    compare_title = f"{first_ch.get('group') or 'group'} {first_ch.get('axis') or ''}".strip()
    ax.set_title(f'Compare Order Cut - {compare_title}')
    ax.set_xlabel(x_label)
    ax.set_ylabel(amplitude_label)
    ax.grid(True)
    ax.legend(fontsize=8)
    _apply_xy_limits(ax, limits)

    figure.tight_layout()
    canvas.draw()

    lines = ['Compare order cut completed', f'Datasets compared: {len(outs)}', f'X axis: {x_label}', '']
    for out in outs:
        ch = out['channel_info']
        lines.extend([
            f"Dataset: {out.get('dataset_name')}",
            f"Signal key: {ch['signal_key']}",
            f"Name: {ch['name']}",
            f"Type: {ch['channel_type']}",
            f"Group: {ch['group']}",
            f"Axis: {ch['axis']}",
            '',
        ])
    info_widget.setPlainText('\n'.join(lines))
    if status_callback:
        status_callback('Compare order cut completed')


def plot_rms_band_results(figure, canvas, info_widget, outs: list[dict], x_axis_mode: str, limits: dict, status_callback=None) -> None:
    figure.clear()

    n = len(outs)
    ncols = 1 if n == 1 else 2 if n <= 4 else 3
    nrows = int(np.ceil(n / ncols))
    x_label = 'RPM' if x_axis_mode == 'rpm' else 'Time [s]'
    amplitude_label = 'Amplitude'

    for i, out in enumerate(outs):
        ch = out['channel_info']
        ax = figure.add_subplot(nrows, ncols, i + 1)
        for band in out['bands']:
            x = band['x_rpm'] if x_axis_mode == 'rpm' else band['x_time']
            y = band['y']
            amplitude_label = band['amplitude_label']
            ax.plot(x, y, label=f"{band['fmin']:g}-{band['fmax']:g} Hz")
        ax.set_title(f"{ch['signal_key']} | {ch['name']}")
        ax.set_xlabel(x_label)
        ax.set_ylabel(amplitude_label)
        ax.grid(True)
        ax.legend(fontsize=8)
        _apply_xy_limits(ax, limits)

    figure.tight_layout()
    canvas.draw()

    lines = ['RMS band completed', f'Channels plotted: {len(outs)}', f'X axis: {x_label}', '']
    for out in outs:
        ch = out['channel_info']
        lines.extend([
            f"Signal key: {ch['signal_key']}",
            f"Name: {ch['name']}",
            f"Type: {ch['channel_type']}",
            f"Unit: {ch['unit']}",
            f"Group: {ch['group']}",
            f"Axis: {ch['axis']}",
            'Bands:',
        ])
        for band in out['bands']:
            lines.append(f"- {band['fmin']:g}-{band['fmax']:g} Hz | points={len(band['y'])} | scaling={band['scaling']}")
        lines.append('')

    info_widget.setPlainText('\n'.join(lines))
    if status_callback:
        status_callback('RMS band completed')


def plot_compare_rms_band_results(figure, canvas, info_widget, outs: list[dict], x_axis_mode: str, limits: dict, status_callback=None) -> None:
    figure.clear()
    ax = figure.add_subplot(111)

    x_label = 'RPM' if x_axis_mode == 'rpm' else 'Time [s]'
    amplitude_label = 'Amplitude'
    first_ch = outs[0]['channel_info']
    compare_title = f"{first_ch.get('group') or 'group'} {first_ch.get('axis') or ''}".strip()

    for out in outs:
        dataset_name = out.get('dataset_name', 'dataset')
        for band in out['bands']:
            x = band['x_rpm'] if x_axis_mode == 'rpm' else band['x_time']
            y = band['y']
            amplitude_label = band['amplitude_label']
            ax.plot(x, y, label=f"{dataset_name} | {band['fmin']:g}-{band['fmax']:g} Hz")

    ax.set_title(f'Compare RMS Band - {compare_title}')
    ax.set_xlabel(x_label)
    ax.set_ylabel(amplitude_label)
    ax.grid(True)
    ax.legend(fontsize=8)
    _apply_xy_limits(ax, limits)

    figure.tight_layout()
    canvas.draw()

    lines = ['Compare RMS band completed', f'Datasets compared: {len(outs)}', f'Channel: {compare_title}', f'X axis: {x_label}', '']
    for out in outs:
        ch = out['channel_info']
        lines.extend([
            f"Dataset: {out.get('dataset_name')}",
            f"Signal key: {ch['signal_key']}",
            f"Name: {ch['name']}",
            f"Type: {ch['channel_type']}",
            f"Group: {ch['group']}",
            f"Axis: {ch['axis']}",
            'Bands:',
        ])
        for band in out['bands']:
            lines.append(f"- {band['fmin']:g}-{band['fmax']:g} Hz | points={len(band['y'])} | scaling={band['scaling']}")
        lines.append('')

    info_widget.setPlainText('\n'.join(lines))
    if status_callback:
        status_callback('Compare RMS band completed')


def plot_stft_matrix_results(figure, canvas, info_widget, outs: list[dict], limits: dict, overlay_text: str, status_callback=None) -> None:
    figure.clear()

    dataset_names: list[str] = []
    channel_labels: list[str] = []

    for out in outs:
        ds_name = out.get('dataset_name', 'dataset')
        ch = out['channel_info']
        ch_label = f"{ch.get('group') or ch['signal_key']} {ch.get('axis') or ''}".strip()

        if ds_name not in dataset_names:
            dataset_names.append(ds_name)
        if ch_label not in channel_labels:
            channel_labels.append(ch_label)

    nrows = len(dataset_names)
    ncols = len(channel_labels)
    if nrows == 0 or ncols == 0:
        return

    global_vmin, global_vmax = _compute_color_limits([out['S'] for out in outs], limits)

    try:
        overlay_orders = _parse_orders_text(overlay_text)
    except Exception:
        overlay_orders = []

    # Dictionary so missing dataset/channel combinations remain blank.
    out_by_cell: dict[tuple[str, str], dict] = {}
    for out in outs:
        ds_name = out.get('dataset_name', 'dataset')
        ch = out['channel_info']
        ch_label = f"{ch.get('group') or ch['signal_key']} {ch.get('axis') or ''}".strip()
        out_by_cell[(ds_name, ch_label)] = out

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
    for col, ch_label in enumerate(channel_labels):
        header_ax = figure.add_subplot(gs[0, col + 1])
        header_ax.axis('off')
        header_ax.text(0.5, 0.5, ch_label, ha='center', va='center', fontsize=10, fontweight='bold')

    mesh = None
    axes = []

    # Shared limits are applied via explicit xlim/ylim.
    for row, ds_name in enumerate(dataset_names):
        label_ax = figure.add_subplot(gs[row + 1, 0])
        label_ax.axis('off')
        label_ax.text(0.98, 0.5, ds_name, ha='right', va='center', fontsize=9, fontweight='bold')

        for col, ch_label in enumerate(channel_labels):
            ax = figure.add_subplot(gs[row + 1, col + 1])
            axes.append(ax)

            out = out_by_cell.get((ds_name, ch_label))
            if out is None:
                ax.axis('off')
                continue

            f = out['f']
            y_axis = out['y_axis']
            S = out['S']

            mesh = ax.pcolormesh(
                f,
                y_axis,
                S,
                shading='auto',
                cmap='jet',
                vmin=global_vmin,
                vmax=global_vmax,
            )

            _apply_stft_axis_limits(ax, f, y_axis, limits)
            _overlay_orders(ax, out, y_axis, overlay_orders, linewidth=1.0)

            # Minimal tick labels to keep the matrix readable.
            if row < nrows - 1:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel('Frequency [Hz]', fontsize=8)

            if col > 0:
                ax.tick_params(labelleft=False)
            else:
                ax.set_ylabel(out.get('y_axis_label', 'Y'), fontsize=8)

            ax.tick_params(axis='both', labelsize=7)

    if mesh is not None:
        cax = figure.add_subplot(gs[1:, -1])
        cbar = figure.colorbar(mesh, cax=cax)
        cbar.set_label(outs[0].get('amplitude_label', 'Amplitude'))

    figure.suptitle('STFT matrix compare', fontsize=12)
    # Avoid tight_layout here: GridSpec already controls the matrix geometry.
    canvas.draw()

    info_widget.setPlainText('\n'.join([
        'STFT matrix compare completed',
        f'Datasets: {len(dataset_names)}',
        f'Channels: {len(channel_labels)}',
        f'Plots: {len(outs)}',
    ]))

    if status_callback:
        status_callback('STFT matrix compare completed')
