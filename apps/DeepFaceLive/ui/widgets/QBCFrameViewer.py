import sys

import numpy as np
from localization import L
from resources.fonts import QXFontDB
from xlib import image as lib_image
from xlib import qt as qtx

from ... import backend


class QBCFrameViewer(qtx.QXCollapsibleSection):
    _title = '@QBCFrameViewer.title'

    def __init__(self,  backed_weak_heap : backend.BackendWeakHeap,
                        bc : backend.BackendConnection,
                        preview_width=256):
        self._timer = qtx.QXTimer(interval=16, timeout=self._on_timer_16ms, start=True)

        self._backed_weak_heap = backed_weak_heap
        self._bc = bc
        self._bcd_id = None
        self._frame_buffer = None

        layered_images = self._layered_images = qtx.QXFixedLayeredImages(preview_width, preview_width)
        info_label = self._info_label = qtx.QXLabel( font=QXFontDB.get_fixedwidth_font(size=7))

        main_l = qtx.QXVBoxLayout([ (layered_images, qtx.AlignCenter),
                                    (info_label, qtx.AlignCenter), ])
        super().__init__(title=L(self._title), content_layout=main_l)

    def _image_name(self, bcd):
        return bcd.get_frame_image_name()

    def _on_timer_16ms(self):
        top_qx = self.get_top_QXWindow()
        if not self.is_opened() or (top_qx is not None and top_qx.is_minimized()):
            return

        bcd_id = self._bc.get_write_id()
        if self._bcd_id == bcd_id:
            return

        self._bcd_id = bcd_id
        bcd = self._bc.get_by_id(bcd_id)
        if bcd is None:
            return

        # Qt paints on this thread. Release the old QImage before reusing its storage.
        self._layered_images.clear_images()
        bcd.assign_weak_heap(self._backed_weak_heap)
        name = self._image_name(bcd)
        if sys.platform == 'win32':
            frame = self._frame_buffer = bcd.copy_image(name, self._frame_buffer)
        else:
            frame = bcd.get_image(name)
        if frame is not None:
            if frame.dtype != np.uint8:
                frame = lib_image.ImageProcessor(frame).to_uint8().get_image('HWC')
            self._layered_images.add_image(frame)
            h, w = frame.shape[:2]
            self._info_label.setText(f'{name} {w}x{h}')

    def clear(self):
        self._layered_images.clear_images()
        self._frame_buffer = None
