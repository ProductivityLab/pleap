# PLEAP - Productivity Lab Efficiency Analysis Program
# Copyright (C) 2025-2026 Changhee Kim, Productivity Lab,
#                         Incheon National University
#
# This program is free software: you can redistribute it and/or modify it
# under the terms of the GNU General Public License as published by the Free
# Software Foundation, either version 3 of the License, or (at your option)
# any later version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
# FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License for
# more details.
#
# You should have received a copy of the GNU General Public License along
# with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Fonts and sizes: what makes the window look right on different displays.

Qt 5 leaves two things as they were on old versions of Windows unless told
otherwise.  It takes the interface font Windows keeps for old programs, which
on Korean Windows is Gulim.  And it scales the text with the display but not
the window, so at 175 % the window opened too small for its own text and hid
the tabs from "7. Visualization" on.
"""

import sys

from PyQt5 import QtCore, QtGui, QtWidgets


def prepare_display():
    """Scale the whole window with the display.  Call before QApplication.

    The factor is used as it is, which is also what Qt 6 does.  Qt 5 would round
    150 % up to 200 %, and the window would not fit a 1920 x 1080 laptop.
    """
    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling, True)
    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_UseHighDpiPixmaps, True)
    QtGui.QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        QtCore.Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)


def use_system_font(app):
    """Take the font Windows uses for its own windows: Malgun Gothic, Segoe UI."""
    if sys.platform == "win32":
        app.setFont(app.font("QMessageBox"))


def mono_font(size=10):
    """Consolas for results in columns, and Malgun Gothic for the Korean in them."""
    font = QtGui.QFont("Consolas", size)
    font.setFamilies(["Consolas", "Malgun Gothic"])
    return font


def sharp_pixmap(path, height, widget):
    """The picture at ``height`` with as many pixels as ``widget``'s display has."""
    ratio = widget.devicePixelRatioF()
    pm = QtGui.QPixmap(path).scaledToHeight(round(height * ratio),
                                            QtCore.Qt.SmoothTransformation)
    pm.setDevicePixelRatio(ratio)
    return pm


def fit_to_screen(win, area=None, frame=40):
    """Centre ``win`` and make it no larger than the free part of the screen.

    ``frame`` is room for the title bar, which Qt does not count in the size.
    """
    if area is None:
        area = QtWidgets.QApplication.primaryScreen().availableGeometry()
    win.resize(min(win.width(), area.width()),
               min(win.height(), area.height() - frame))
    win.move(area.x() + max(0, (area.width() - win.width()) // 2),
             area.y() + max(0, (area.height() - frame - win.height()) // 2))
