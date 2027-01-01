import os
from pathlib import Path

from localization import L
from resources.gfx import QXImageDB
from xlib import qt as qtx


def _show_folder(parent, folder):
    dialog = qtx.QDialog(parent)
    dialog.setAttribute(qtx.Qt.WidgetAttribute.WA_DeleteOnClose)
    dialog.setWindowTitle(f'DeepFaceLive — {folder.name or folder}')
    dialog.resize(560, 320)

    path = qtx.QLineEdit(str(folder))
    path.setReadOnly(True)
    copy = qtx.QPushButton(L('@common.copy_folder_path'))
    copy.clicked.connect(path.selectAll)
    copy.clicked.connect(path.copy)
    row = qtx.QHBoxLayout()
    row.addWidget(path)
    row.addWidget(copy)

    files = qtx.QTreeView()
    model = qtx.QFileSystemModel(files)
    model.setReadOnly(True)
    files.setModel(model)
    files.setRootIndex(model.setRootPath(str(folder)))
    files.setColumnHidden(2, True)
    files.header().setSectionResizeMode(0, qtx.QHeaderView.ResizeMode.Stretch)
    files.sortByColumn(0, qtx.Qt.SortOrder.AscendingOrder)
    files.setSortingEnabled(True)

    hint = qtx.QLabel(L('@common.folder_read_only'))
    hint.setWordWrap(True)
    layout = qtx.QVBoxLayout(dialog)
    layout.addWidget(hint)
    layout.addLayout(row)
    layout.addWidget(files)
    dialog.show()


def open_folder(parent, folder: Path):
    folder = folder.absolute()
    if not folder.is_dir():
        message = L('@common.folder_unavailable')
        qtx.QMessageBox.warning(parent, L('@common.open_folder'), f'{message}\n{folder}')
        return

    if os.name == 'nt':
        # Launching explorer.exe directly can succeed without opening a window.
        try:
            os.startfile(folder, 'open')
            return
        except OSError:
            pass
    elif qtx.QDesktopServices.openUrl(qtx.QUrl.fromLocalFile(str(folder))):
        return
    _show_folder(parent, folder)


class QOpenFolderButton(qtx.QXPushButton):
    def __init__(self, folder: Path):
        self._folder = folder
        label = L('@common.open_folder')
        super().__init__(image=QXImageDB.folder_open_outline('light gray'), fixed_size=(24, 22),
                         tooltip_text=f'{label}\n{folder}', released=self._open)
        self.setAccessibleName(label)

    def _open(self):
        open_folder(self, self._folder)
