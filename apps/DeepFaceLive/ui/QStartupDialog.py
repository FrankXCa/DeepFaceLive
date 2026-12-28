from importlib.util import find_spec

from localization import L
from modelhub.runtime import available_device_families
from resources.fonts import QXFontDB
from xlib import qt as qtx


class QStartupDialog(qtx.QDialog):
    """Let a normal launch continue unattended, or pause to edit its options."""

    SECONDS = 15

    def __init__(self, saved):
        super().__init__()
        self._saved = saved
        self.setWindowTitle('DeepFaceLive')
        self.setWindowFlag(qtx.Qt.WindowType.WindowContextHelpButtonHint, False)
        self.setFont(QXFontDB.get_default_font(size=10))
        self.setStyleSheet("""
            QDialog { background: #24282e; color: #f4f6fa; }
            QLabel { color: #f4f6fa; }
            QLabel#detail { color: #b7c1d0; }
            QLabel#status { color: #9acbff; }
            QProgressBar { background: #424951; border: none; border-radius: 2px; }
            QProgressBar::chunk { background: #70b6ff; border-radius: 2px; }
            QCheckBox { spacing: 9px; color: #f4f6fa; }
            QCheckBox:disabled { color: #929aa4; }
            QCheckBox::indicator { width: 15px; height: 15px; }
            QCheckBox::indicator:unchecked { background: #24282e; border: 1px solid #8e9bae; border-radius: 3px; }
            QCheckBox::indicator:unchecked:disabled { border-color: #535e6e; }
            QComboBox { combobox-popup: 0; padding: 6px 10px; background: #373e48; color: #f4f6fa; }
            QComboBox QAbstractItemView { background: #2b3038; color: #f4f6fa; }
            QComboBox QAbstractItemView::item { padding: 5px 8px; }
            QComboBox QAbstractItemView::item:selected:enabled { background: #415a76; color: #f4f6fa; }
            QComboBox QAbstractItemView::item:disabled { color: #858e9b; }
            QPushButton { padding: 7px 13px; background: #373e48; border: 1px solid #515a68;
                          border-radius: 5px; color: #f4f6fa; }
            QPushButton:hover { background: #47525f; }
            QPushButton#start { background: #90c6ff; border-color: #90c6ff; color: #132234; }
            QPushButton#start:hover { background: #b6daff; }
            QPushButton:focus { border-color: white; }
        """)
        layout = qtx.QVBoxLayout(self)
        layout.setSizeConstraint(qtx.QLayout.SizeConstraint.SetFixedSize)
        layout.setContentsMargins(24, 22, 24, 22)
        layout.setSpacing(6)
        header = qtx.QHBoxLayout()
        icon = qtx.QLabel()
        icon.setPixmap(self.windowIcon().pixmap(48, 48))
        header.addWidget(icon)
        header.addSpacing(8)
        info = qtx.QVBoxLayout()
        title = qtx.QLabel('DeepFaceLive')
        title.setFont(QXFontDB.get_default_font(size=15, bold=True))
        info.addWidget(title)
        self._status = qtx.QLabel()
        self._status.setObjectName('status')
        info.addWidget(self._status)
        header.addLayout(info, 1)
        layout.addLayout(header)
        layout.addSpacing(7)
        self._progress = qtx.QProgressBar()
        self._progress.setRange(0, self.SECONDS)
        self._progress.setFixedHeight(4)
        self._progress.setTextVisible(False)
        layout.addWidget(self._progress)

        layout.addSpacing(10)
        row = qtx.QHBoxLayout()
        device_label = qtx.QLabel(L('@common.device'))
        row.addWidget(device_label)
        row.addSpacing(12)
        self._device = qtx.QComboBox()
        self._device.setMinimumWidth(264)
        self._device.setItemDelegate(qtx.QStyledItemDelegate(self._device))
        device_label.setBuddy(self._device)
        self._device.setAccessibleName(device_label.text())
        self._device.addItem(self._text('nvidia'), 'NVIDIA')
        self._device.addItem(self._text('amd'), 'AMD')
        self._device.addItem('CPU', 'CPU')
        self._device.activated.connect(self._select_device)
        row.addWidget(self._device, 1)
        layout.addLayout(row)
        self._device_hint = qtx.QLabel()
        self._device_hint.setObjectName('detail')
        self._device_hint.setFont(QXFontDB.get_default_font(size=9))
        layout.addWidget(self._device_hint)

        layout.addSpacing(10)
        self._disable = qtx.QCheckBox(self._text('disable'))
        has_ort = find_spec('onnxruntime') is not None
        self._legacy_only = has_ort and find_spec('torch') is None
        self._disable.setEnabled(has_ort and not self._legacy_only)
        self._disable.pressed.connect(self._edit)
        self._disable.toggled.connect(
            lambda: self._refresh_devices(self.fallback_from or self._device.currentData()))
        layout.addWidget(self._disable)
        hint = qtx.QLabel(self._text('legacy' if has_ort else 'missing'))
        hint.setObjectName('detail')
        hint.setIndent(26)
        hint.setFont(self._device_hint.font())
        self._disable.setAccessibleDescription(hint.text())
        layout.addWidget(hint)

        layout.addSpacing(17)
        buttons = qtx.QHBoxLayout()
        self._reset = qtx.QPushButton(self._text('reset'))
        self._reset.setAutoDefault(False)
        self._reset.clicked.connect(lambda: self._load({}))
        buttons.addWidget(self._reset)
        buttons.addStretch()
        self._change = qtx.QPushButton()
        self._change.setAutoDefault(False)
        self._change.pressed.connect(self._toggle_edit)
        buttons.addWidget(self._change)
        self._start = qtx.QPushButton()
        self._start.setObjectName('start')
        self._start.setDefault(True)
        self._start.setFocus()
        self._start.clicked.connect(self.accept)
        buttons.addWidget(self._start)
        layout.addLayout(buttons)

        self._timer = qtx.QTimer(self)
        self._timer.setTimerType(qtx.Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._tick)
        self.finished.connect(self._timer.stop)
        self._device.installEventFilter(self)
        self._count_down()

    @staticmethod
    def _text(key):
        return L('@QStartupDialog.' + key)

    def eventFilter(self, obj, event):
        # Stop before opening the list, even if the user hasn't picked an item.
        if obj is self._device and event.type() in (qtx.QEvent.Type.MouseButtonPress,
                                                     qtx.QEvent.Type.KeyPress, qtx.QEvent.Type.Wheel):
            self._edit()
        return super().eventFilter(obj, event)

    def options(self):
        return {'device': self._device.currentData(), 'disable_torch': self._disable.isChecked()}

    def _load(self, options):
        disable = options.get('disable_torch', False) if self._disable.isEnabled() else self._legacy_only
        with qtx.QSignalBlocker(self._disable):
            self._disable.setChecked(disable)
        self._refresh_devices(options.get('device', 'NVIDIA'))

    def _refresh_devices(self, preferred):
        available = available_device_families(self._disable.isChecked())
        for i in range(self._device.count()):
            self._device.model().item(i).setEnabled(self._device.itemData(i) in available)

        # Keep a GPU preference across engine changes until the user picks another device.
        self.fallback_from = preferred if preferred not in available else None
        active = 'CPU' if self.fallback_from else preferred
        self._device.setCurrentIndex(self._device.findData(active))
        self._device_hint.setText(self._text('cpu_active').format(self.fallback_from)
                                  if self.fallback_from else self._text('availability'))

    def _select_device(self):
        self._edit()
        self.fallback_from = None
        self._device_hint.setText(self._text('availability'))

    def _count_down(self):
        self.editing = False
        self._load(self._saved)
        self._reset.hide()
        self._change.setText(self._text('change'))
        self._start.setText(self._text('start'))
        self._remaining = self.SECONDS + 1
        self._tick()
        self._timer.start(1000)

    def _tick(self):
        self._remaining -= 1
        if self._remaining == 0:
            self.accept()
            return
        self._status.setText(self._text('countdown').format(self._remaining))
        self._progress.setValue(self._remaining)

    def _edit(self):
        self.editing = True
        self._timer.stop()
        self._status.setText(self._text('paused'))
        self._progress.setValue(0)
        self._reset.show()
        self._change.setText(self._text('back'))
        self._start.setText(self._text('save'))

    def _toggle_edit(self):
        if not self.editing:
            self._edit()
        else:
            self._count_down()
