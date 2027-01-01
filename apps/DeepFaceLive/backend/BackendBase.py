import multiprocessing
import pickle
import sys
import time
from enum import IntEnum
from typing import List, Union, Tuple

import numpy as np
from modelhub.runtime import device_family
from xlib import appargs
from xlib import mp as lib_mp
from xlib import time as lib_time
from xlib.mp import csw as lib_csw
from xlib.python.EventListener import EventListener

from xlib.face import FRect, FLandmarks2D, FPose

class BackendFaceSwapInfo:
    def __init__(self):
        self.image_name = None
        self.face_urect : FRect = None
        self.face_pose : FPose = None
        self.face_ulmrks : FLandmarks2D = None

        self.face_resolution : int = None
        self.face_align_image_name : str = None
        self.face_align_mask_name : str = None
        self.face_align_lmrks_mask_name : str = None
        self.face_anim_image_name : str = None
        self.face_swap_image_name : str = None
        self.face_swap_mask_name : str = None

        self.image_to_align_uni_mat = None
        self.face_align_ulmrks : FLandmarks2D = None

    def __getstate__(self):
        return self.__dict__.copy()

    def __setstate__(self, d):
        self.__init__()
        self.__dict__.update(d)

class BackendConnectionData:
    """
    data class for BackendConnection

    Should not contain large buffers.
    Large buffers are stored via MPWeakHeap
    """

    def __init__(self, uid ):
        super().__init__()
        self._weak_heap = None
        self._weak_heap_refs = {}
        self._weak_heap_image_infos = {}

        self._uid = uid
        self._is_frame_reemitted = None

        self._frame_image_name = None
        self._frame_count = None
        self._frame_num = None
        self._frame_fps = None
        self._frame_timestamp = None
        self._camera_tick = None
        self._merged_image_name = None
        self.merge_revision = None
        self.frame_adjusted = False

        self._face_swap_info_list = []

    def __getstate__(self, ):
        d = self.__dict__.copy()
        d['_weak_heap'] = None
        return d

    def assign_weak_heap(self, weak_heap : lib_mp.MPWeakHeap):
        self._weak_heap = weak_heap

    def set_file(self, key, data : Union[bytes, bytearray, memoryview]):
        self._weak_heap_refs[key] = self._weak_heap.add_data(data)

    def get_file(self, key, *, out=None) -> Union[bytearray, memoryview, None]:
        ref = self._weak_heap_refs.get(key, None)
        if ref is not None:
            return self._weak_heap.get_data(ref, out=out)
        return None

    def set_image(self, key, image : np.ndarray):
        """
        store image to weak heap

            key

            image  np.ndarray
        """
        self.set_file(key, image.data)
        self._weak_heap_image_infos[key] = (image.shape, image.dtype)

    def get_image_shape_dtype(self, key) -> Union[None, Tuple[List, np.dtype]]:
        """
        returns (image shape, dtype) or (None, None) if file does not exist
        """
        if key is None:
            return (None, None)
        image_info = self._weak_heap_image_infos.get(key, None)
        if image_info is not None:
            shape, dtype = image_info
            return shape, dtype
        return (None, None)

    def get_image(self, key, *, out=None) -> Union[np.ndarray, None]:
        if key is None:
            return None
        image_info = self._weak_heap_image_infos.get(key, None)
        buffer = self.get_file(key, out=out)

        if image_info is not None and buffer is not None:
            shape, dtype = image_info
            return np.ndarray(shape, dtype=dtype, buffer=buffer)
        return None

    def read_image(self, key, read):
        """Return owned results from a synchronous read of the shared frame."""
        shape, dtype = self.get_image_shape_dtype(key)
        ref = self._weak_heap_refs.get(key)
        if shape is None or ref is None:
            return None

        def apply(data):
            return read(np.ndarray(shape, dtype=dtype, buffer=data))

        return self._weak_heap.read_data(ref, apply)

    def crop_faces(self, crop):
        faces = self.get_face_swap_info_list()
        if not faces:
            return []

        def cut(frame):
            return [crop(frame, fsi) for fsi in faces]

        return self.read_image(self.get_frame_image_name(), cut)

    def copy_image(self, key, buffer):
        """Copy into reusable storage, resizing it when the image format changes."""
        shape, dtype = self.get_image_shape_dtype(key)
        if shape is None:
            return None
        if buffer is None or buffer.shape != shape or buffer.dtype != dtype:
            buffer = np.empty(shape, dtype=dtype)
        if self.get_file(key, out=memoryview(buffer).cast('B')) is None:
            return None
        return buffer

    def get_uid(self) -> int: return self._uid

    def get_is_frame_reemitted(self) -> Union[bool, None]: return self._is_frame_reemitted
    def set_is_frame_reemitted(self, is_frame_reemitted : bool): self._is_frame_reemitted = is_frame_reemitted
    def get_frame_count(self) -> Union[int, None]: return self._frame_count
    def set_frame_count(self, frame_count : int): self._frame_count = frame_count
    def get_frame_num(self) -> Union[int, None]: return self._frame_num
    def set_frame_num(self, frame_num : int): self._frame_num = frame_num
    def get_frame_fps(self) -> Union[float, None]: return self._frame_fps
    def set_frame_fps(self, frame_fps  : float): self._frame_fps = frame_fps
    def get_frame_timestamp(self) -> Union[float, None]: return self._frame_timestamp
    def set_frame_timestamp(self, frame_timestamp : float): self._frame_timestamp = frame_timestamp

    def get_camera_tick(self): return self._camera_tick
    def set_camera_tick(self, tick : float): self._camera_tick = tick

    def get_frame_image_name(self) -> Union[str, None]: return self._frame_image_name
    def set_frame_image_name(self, frame_image_name : str): self._frame_image_name = frame_image_name
    def get_merged_image_name(self) -> Union[str, None]: return self._merged_image_name
    def set_merged_image_name(self, merged_frame_name : str): self._merged_image_name = merged_frame_name

    def get_face_swap_info_list(self) -> List[BackendFaceSwapInfo]: return self._face_swap_info_list
    def add_face_swap_info(self, fsi : BackendFaceSwapInfo):
        if not isinstance(fsi, BackendFaceSwapInfo):
            raise ValueError(f'fsi must be an instance of BackendFaceSwapInfo')
        self._face_swap_info_list.append(fsi)



class MergedFrameFormat(IntEnum):
    FLOAT32 = 0
    UINT8 = 1
    UINT8_ROUNDED = 2


class BackendConnection:
    def __init__(self, multi_producer=False):
        self._rd = lib_mp.MPSPSCMRRingData(table_size=8192, heap_size_mb=8, multi_producer=multi_producer)
        self._merged_format = multiprocessing.RawValue('b', MergedFrameFormat.FLOAT32)

    def set_merged_format(self, fmt: MergedFrameFormat):
        self._merged_format.value = fmt

    def get_merged_format(self) -> MergedFrameFormat:
        return MergedFrameFormat(self._merged_format.value)

    def write(self, bcd : BackendConnectionData):
        self._rd.write( pickle.dumps(bcd) )

    def read(self, timeout : float = 0) -> Union[BackendConnectionData, None]:
        b = self._rd.read(timeout=timeout)
        if b is not None:
            return pickle.loads(b)
        return None

    def forward_to(self, destination, timeout=0):
        """Relay an unchanged packet without rebuilding its face metadata."""
        packet = self._rd.read(timeout=timeout)
        if packet is None:
            return False
        destination._rd.write(packet)
        return True

    def get_write_id(self) -> int:
        return self._rd.get_write_id()

    def get_by_id(self, id) -> Union[BackendConnectionData, None]:
        b = self._rd.get_by_id(id)
        if b is not None:
            return pickle.loads(b)
        return None

    def wait_for_read(self, timeout : float) -> bool:
        """
        returns True if ready to .read()
        """
        return self._rd.wait_for_read(timeout)

    def is_full_read(self, buffer_size=0) -> bool:
        """
        if fully readed by receiver side minus buffer_size
        """
        return self._rd.get_read_id() >= (self._rd.get_write_id() - buffer_size)


class BackendSignal:
    def __init__(self):
        self._ev = multiprocessing.Event()

    def send(self):
        self._ev.set()

    def recv(self):
        is_set = self._ev.is_set()
        if is_set:
            self._ev.clear()
        return is_set

class BackendWeakHeap(lib_mp.MPWeakHeap):
    ...

class BackendDB(lib_csw.DB):
    ...

class BackendWorkerState(lib_csw.WorkerState):
    ...

class BackendHost(lib_csw.Host):
    def __init__(self, backend_db : BackendDB = None,
                       sheet_cls = None,
                       worker_cls = None,
                       worker_state_cls : BackendWorkerState = None,
                       worker_start_args = None,
                       worker_start_kwargs = None):

        super().__init__(db=backend_db,
                         sheet_cls = sheet_cls,
                         worker_cls = worker_cls,
                         worker_state_cls = worker_state_cls,
                         worker_start_args = worker_start_args,
                         worker_start_kwargs = worker_start_kwargs)

        self._profile_timing_evl = EventListener()
        self.call_on_msg('_profile_timing', self._on_profile_timing_msg)

    def _on_profile_timing_msg(self, timing : float):
        self._profile_timing_evl.call(timing)

    def call_on_profile_timing(self, func_or_list):
        self._profile_timing_evl.add(func_or_list)

class BackendWorker(lib_csw.Worker):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._profile_timing_measurer = lib_time.AverageMeasurer(samples=120)

        self.active_device = None
        self._frame_buffer = None

    def read_source_frame(self, bcd):
        return self.read_frame(bcd, bcd.get_frame_image_name())

    def read_frame(self, bcd, name):
        """A worker-local snapshot, valid until the next read by this worker."""
        if sys.platform != 'win32':
            return bcd.get_image(name)
        self._frame_buffer = bcd.copy_image(name, self._frame_buffer)
        return self._frame_buffer

    def can_process_frame(self):
        # Leave the next input in its queue until the downstream worker has
        # picked up our last result. Yield briefly so controls stay responsive.
        if self.bc_out.is_full_read():
            return True
        time.sleep(0.001)
        return False

    def set_device_choices(self, choices, state, default=None):
        # Keep manual overrides separate for each launcher selection. A temporary
        # CPU fallback must not overwrite the user's preferred GPU.
        family = appargs.get_arg_str('DFL_DEVICE')
        self._device_state = state
        self._device_mode = (family, appargs.get_arg_bool('ORT_ONLY')) if family else None
        if family:
            preferred = getattr(state, 'device_overrides', {}).get(self._device_mode)
            if preferred not in choices:
                preferred = next((d for d in choices if device_family(d) == family),
                                 choices[0] if choices else None)
        else:
            preferred = state.device if state.device in choices else default

        self.active_device = preferred
        control = self.get_control_sheet().device
        control.enable()
        control.set_choices(choices, none_choice_name='@misc.auto' if family else '@misc.menu_select')
        control.select(preferred)

    def change_device(self, device):
        state = self._device_state
        if self._device_mode:
            state.device_overrides = getattr(state, 'device_overrides', {})
            state.device_overrides[self._device_mode] = device
        else:
            state.device = device
        self.save_state()
        self.restart()

    def start_profile_timing(self):
        self._profile_timing_measurer.start()

    def stop_profile_timing(self):
        self.send_msg('_profile_timing', self._profile_timing_measurer.stop() )

