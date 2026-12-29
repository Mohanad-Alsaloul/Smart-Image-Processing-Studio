"""Check every combo-box popup using a simulated dark desktop palette."""

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QComboBox

from image_studio.window import MainWindow


def run() -> None:
    app = QApplication.instance() or QApplication([])
    previous_palette = app.palette()
    app.setStyle("Fusion")
    palette = QPalette(previous_palette)
    role = QPalette.ColorRole
    for name, value in (
        (role.Window, "#202020"), (role.Base, "#202020"),
        (role.Text, "#ffffff"), (role.WindowText, "#ffffff"),
        (role.Highlight, "#444444"), (role.HighlightedText, "#ffffff"),
    ):
        palette.setColor(name, QColor(value))
    app.setPalette(palette)
    window = MainWindow()
    try:
        window.show()
        app.processEvents()
        combos = window.findChildren(QComboBox)
        assert combos, "No drop-down controls found"
        for combo in combos:
            view = combo.view()
            view.ensurePolished()
            colors = view.palette()
            assert colors.color(role.Base).name() == "#ffffff", combo.itemText(0)
            assert colors.color(role.Text).name() == "#20324b", combo.itemText(0)
            # Some result-view selectors are disabled until processing; check
            # their future active-state colors as well as enabled widgets.
            active = QPalette.ColorGroup.Active
            assert colors.color(active, role.Highlight).name() == "#2865c8"
            assert colors.color(active, role.HighlightedText).name() == "#ffffff"
        window.module_selector.showPopup()
        app.processEvents()
        assert window.module_selector.view().isVisible()
        window.module_selector.hidePopup()
        print(f"Dropdown theme: {len(combos)} combo boxes verified under dark palette")
    finally:
        window.close()
        app.setPalette(previous_palette)


if __name__ == "__main__":
    run()
