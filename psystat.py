"""PsyStat - a statistical analysis application for psychology and the social sciences.

Copyright (c) 2025-2026 Tery Setiawan. MIT License.

    python psystat.py                        start the program
    python psystat.py --selftest [logfile]   check the installation

The program itself is in the package psystat_lib.
"""
import sys
import traceback

from PyQt6.QtWidgets import QApplication, QMessageBox

from psystat_lib.selftest import _psystat_selftest
from psystat_lib.ui.window import PsyStat
from psystat_lib.widgets import _ui_font


def _psystat_excepthook(exc_type, exc, tb):
    """PyQt6 aborts the whole process on an unhandled exception inside a slot. Log it and show a dialog instead, so one bad
    click never kills the program."""
    print("".join(traceback.format_exception(exc_type, exc, tb)), file=sys.stderr)
    try:
        QMessageBox.critical(None, "PsyStat - Unexpected error", f"{exc_type.__name__}: {exc}")
    except Exception:
        pass


def main():
    app = QApplication(sys.argv)
    if len(sys.argv) > 1 and sys.argv[1] == '--selftest':
        return _psystat_selftest(sys.argv[2] if len(sys.argv) > 2 else None)
    sys.excepthook = _psystat_excepthook
    app.setFont(_ui_font(10))
    window = PsyStat()
    window.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
