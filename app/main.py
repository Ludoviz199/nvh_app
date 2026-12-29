from __future__ import annotations

import sys

from matplotlib import rcParams
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

from app.gui.main_window import MainWindow


def _apply_dark_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    palette = app.palette()
    role = QPalette.ColorRole
    colors = {
        role.Window: "#252526",
        role.WindowText: "#d4d4d4",
        role.Base: "#1e1e1e",
        role.AlternateBase: "#252526",
        role.Text: "#d4d4d4",
        role.Button: "#333333",
        role.ButtonText: "#d4d4d4",
        role.PlaceholderText: "#969696",
        role.Highlight: "#094771",
        role.HighlightedText: "#ffffff",
        role.ToolTipBase: "#252526",
        role.ToolTipText: "#d4d4d4",
        role.Link: "#4daafc",
    }
    for color_role, color in colors.items():
        palette.setColor(color_role, QColor(color))
    for color_role in (role.WindowText, role.Text, role.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, color_role, QColor("#858585"))
    app.setPalette(palette)


def main() -> int:
    app = QApplication(sys.argv)
    _apply_dark_theme(app)
    rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })
    window = MainWindow()
    window.showMaximized()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
