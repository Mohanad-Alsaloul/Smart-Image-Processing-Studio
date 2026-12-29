"""Launch the desktop application with the project's virtual environment."""

import sys

from PySide6.QtWidgets import QApplication

from image_studio.window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Smart Image Processing Studio")
    app.setOrganizationName("Image Processing Course")
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
