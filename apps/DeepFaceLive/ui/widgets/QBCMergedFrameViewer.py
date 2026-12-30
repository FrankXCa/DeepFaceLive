from .QBCFrameViewer import QBCFrameViewer


class QBCMergedFrameViewer(QBCFrameViewer):
    _title = '@QBCMergedFrameViewer.title'

    def _image_name(self, bcd):
        return bcd.get_merged_image_name()
