import gc
from importlib.util import find_spec
from pathlib import Path
import sys
import time
from typing import Dict
import warnings

import numpy as np
from localization import L
from modelhub import DFLive
from xlib import os as lib_os
from xlib.image.ImageProcessor import ImageProcessor
from xlib.mp import csw as lib_csw
from xlib.python import all_is_not_None

from .FaceMerger import DFMMerger
from .BackendBase import (BackendConnection, BackendDB, BackendHost,
                          BackendSignal, BackendWeakHeap, BackendWorker,
                          BackendWorkerState)


class FaceSwapDFM(BackendHost):
    def __init__(self, weak_heap : BackendWeakHeap, reemit_frame_signal : BackendSignal, bc_in : BackendConnection, bc_out : BackendConnection, dfm_models_path : Path, backend_db : BackendDB = None,
                  id : int = 0, *, merge_settings=None):
        self._id = id
        super().__init__(backend_db=backend_db,
                         sheet_cls=Sheet,
                         worker_cls=FaceSwapDFMWorker,
                         worker_state_cls=WorkerState,
                         worker_start_args=[weak_heap, reemit_frame_signal, bc_in, bc_out, dfm_models_path, merge_settings])

    def get_control_sheet(self) -> 'Sheet.Host': return super().get_control_sheet()

    def _get_name(self):
        return super()._get_name()# + f'{self._id}'

class FaceSwapDFMWorker(BackendWorker):
    inline_merger = None
    _engines = ('PyTorch', 'TensorRT FP32')
    _installer = 'tools/install_tensorrt.bat' if sys.platform == 'win32' else 'requirements-tensorrt.txt'
    _engine_job = None

    def get_state(self) -> 'WorkerState': return super().get_state()
    def get_control_sheet(self) -> 'Sheet.Worker': return super().get_control_sheet()

    def on_start(self, weak_heap : BackendWeakHeap, reemit_frame_signal : BackendSignal, bc_in : BackendConnection, bc_out : BackendConnection, dfm_models_path : Path, merge_settings=None):
        self.weak_heap = weak_heap
        self.reemit_frame_signal = reemit_frame_signal
        self.bc_in = bc_in
        self.bc_out = bc_out
        self.dfm_models_path = dfm_models_path
        self.inline_merger = DFMMerger(merge_settings) if merge_settings is not None else None

        self.dfm_model_initializer = None
        self.dfm_model = None

        lib_os.set_timer_resolution(1)

        state, cs = self.get_state(), self.get_control_sheet()

        cs.model.call_on_selected(self.on_cs_model)
        cs.device.call_on_selected(self.on_cs_device)
        cs.swap_all_faces.call_on_flag(self.on_cs_swap_all_faces)
        cs.face_id.call_on_number(self.on_cs_face_id)
        cs.morph_factor.call_on_number(self.on_cs_morph_factor)
        cs.presharpen_amount.call_on_number(self.on_cs_presharpen_amount)
        cs.pre_gamma_red.call_on_number(self.on_cs_pre_gamma_red)
        cs.pre_gamma_green.call_on_number(self.on_cs_pre_gamma_green)
        cs.pre_gamma_blue.call_on_number(self.on_cs_pre_gamma_blue)
        cs.post_gamma_red.call_on_number(self.on_cs_post_gamma_red)
        cs.post_gamma_blue.call_on_number(self.on_cs_post_gamma_blue)
        cs.post_gamma_green.call_on_number(self.on_cs_post_gamma_green)
        cs.two_pass.call_on_flag(self.on_cs_two_pass)

        self.set_device_choices(DFLive.get_available_devices(), state)

    def on_cs_device(self, idx, device):
        state, cs = self.get_state(), self.get_control_sheet()
        if device is not None and self.active_device == device:
            cs.model.enable()
            cs.model.set_choices( DFLive.get_available_models_info(self.dfm_models_path), none_choice_name='@misc.menu_select')
            cs.model.select(state.model)
        else:
            self.change_device(device)

    def on_cs_model(self, idx, model):
        state, cs = self.get_state(), self.get_control_sheet()

        if state.model == model:
            # Models compare by name. Resolve the path in the current workspace.
            state.model = model
            state.model_state = state.models_state[model.get_name()] = state.models_state.get(model.get_name(), ModelState())
            self.dfm_model_initializer = DFLive.DFMModel_from_info(state.model, self.active_device)
            self.set_busy(True)
        else:
            state.model = model
            self.save_state()
            self.restart()

    def on_cs_engine(self, idx, engine):
        if idx is None or self._engine_job is not None:
            return
        state, cs = self.get_state(), self.get_control_sheet()
        if idx == 0:
            if state.model_state.use_tensorrt:
                state.model_state.use_tensorrt = False
                self.save_state()
                self.restart()
            return

        from concurrent.futures import ThreadPoolExecutor
        from threading import Event

        # Keep processing stop requests during a first build. Do not pass
        # unswapped frames downstream while the model is being prepared.
        self._cancel = Event()
        self._builder = ThreadPoolExecutor(max_workers=1)
        self._engine_job = self._builder.submit(self.dfm_model.enable_tensorrt, self._cancel)
        cs.model_dl_error.set_error(None)
        cs.device.freeze()
        cs.model.freeze()
        cs.engine.freeze()
        cs.engine.set_choices(['@FaceSwapDFM.preparing'])
        cs.engine.select(0)

    def _finish_engine(self):
        from torch import AcceleratorError
        state, cs = self.get_state(), self.get_control_sheet()
        self._builder.shutdown()
        try:
            self._engine_job.result()
            state.model_state.use_tensorrt = True
        except AcceleratorError:
            raise
        except (ImportError, OSError, ValueError, RuntimeError, TypeError, KeyError, MemoryError) as error:
            warnings.warn(f'TensorRT setup failed: {error}', RuntimeWarning)
            state.model_state.use_tensorrt = False
            if isinstance(error, ImportError):
                message = L('@FaceSwapDFM.install').format(self._installer)
            else:
                message = L('@FaceSwapDFM.fallback')
            cs.model_dl_error.set_error(message)

        cs.engine.set_choices(self._engines)
        cs.engine.select(int(state.model_state.use_tensorrt))
        self._engine_job = None
        cs.engine.enable()
        cs.device.enable()
        cs.model.enable()
        self.save_state()
        self._reemit_after_load()

    def _reemit_after_load(self):
        # Loading a CUDA DFM on Linux can leave a full collection due during
        # streaming. Collect once after the chosen engine finishes setup.
        if sys.platform == 'linux' and self._engine_job is None and self.dfm_model.can_use_tensorrt():
            gc.collect()
        self.reemit_frame_signal.send()

    def on_stop(self):
        if self._engine_job is not None:
            self._cancel.set()
            self._builder.shutdown()

    def on_cs_swap_all_faces(self, swap_all_faces):
        state, cs = self.get_state(), self.get_control_sheet()
        model_state = state.model_state
        if model_state is not None:
            model_state.swap_all_faces = swap_all_faces

            if not swap_all_faces:
                cs.face_id.enable()
                cs.face_id.set_config(lib_csw.Number.Config(min=0, max=999, step=1, decimals=0, allow_instant_update=True))
                cs.face_id.set_number(state.model_state.face_id if state.model_state.face_id is not None else 0)
            else:
                cs.face_id.disable()

            self.save_state()
            self.reemit_frame_signal.send()


    def on_cs_face_id(self, face_id):
        state, cs = self.get_state(), self.get_control_sheet()
        model_state = state.model_state
        if model_state is not None:
            cfg = cs.face_id.get_config()
            face_id = model_state.face_id = int(np.clip(face_id, cfg.min, cfg.max))
            cs.face_id.set_number(face_id)
            self.save_state()
            self.reemit_frame_signal.send()

    def on_cs_presharpen_amount(self, presharpen_amount):
        state, cs = self.get_state(), self.get_control_sheet()
        model_state = state.model_state
        if model_state is not None:
            cfg = cs.presharpen_amount.get_config()
            presharpen_amount = model_state.presharpen_amount = float(np.clip(presharpen_amount, cfg.min, cfg.max))
            cs.presharpen_amount.set_number(presharpen_amount)
            self.save_state()
            self.reemit_frame_signal.send()

    def on_cs_morph_factor(self, morph_factor):
        state, cs = self.get_state(), self.get_control_sheet()
        model_state = state.model_state
        if model_state is not None:
            cfg = cs.morph_factor.get_config()
            morph_factor = model_state.morph_factor = float(np.clip(morph_factor, cfg.min, cfg.max))
            cs.morph_factor.set_number(morph_factor)
            self.save_state()
            self.reemit_frame_signal.send()

    def on_cs_pre_gamma_red(self, pre_gamma_red):
        state, cs = self.get_state(), self.get_control_sheet()
        model_state = state.model_state
        if model_state is not None:
            cfg = cs.pre_gamma_red.get_config()
            pre_gamma_red = model_state.pre_gamma_red = float(np.clip(pre_gamma_red, cfg.min, cfg.max))
            cs.pre_gamma_red.set_number(pre_gamma_red)
            self.save_state()
            self.reemit_frame_signal.send()

    def on_cs_pre_gamma_green(self, pre_gamma_green):
        state, cs = self.get_state(), self.get_control_sheet()
        model_state = state.model_state
        if model_state is not None:
            cfg = cs.pre_gamma_green.get_config()
            pre_gamma_green = model_state.pre_gamma_green = float(np.clip(pre_gamma_green, cfg.min, cfg.max))
            cs.pre_gamma_green.set_number(pre_gamma_green)
            self.save_state()
            self.reemit_frame_signal.send()

    def on_cs_pre_gamma_blue(self, pre_gamma_blue):
        state, cs = self.get_state(), self.get_control_sheet()
        model_state = state.model_state
        if model_state is not None:
            cfg = cs.pre_gamma_blue.get_config()
            pre_gamma_blue = model_state.pre_gamma_blue = float(np.clip(pre_gamma_blue, cfg.min, cfg.max))
            cs.pre_gamma_blue.set_number(pre_gamma_blue)
            self.save_state()
            self.reemit_frame_signal.send()

    def on_cs_post_gamma_red(self, post_gamma_red):
        state, cs = self.get_state(), self.get_control_sheet()
        model_state = state.model_state
        if model_state is not None:
            cfg = cs.post_gamma_red.get_config()
            post_gamma_red = model_state.post_gamma_red = float(np.clip(post_gamma_red, cfg.min, cfg.max))
            cs.post_gamma_red.set_number(post_gamma_red)
            self.save_state()
            self.reemit_frame_signal.send()

    def on_cs_post_gamma_blue(self, post_gamma_blue):
        state, cs = self.get_state(), self.get_control_sheet()
        model_state = state.model_state
        if model_state is not None:
            cfg = cs.post_gamma_blue.get_config()
            post_gamma_blue = model_state.post_gamma_blue = float(np.clip(post_gamma_blue, cfg.min, cfg.max))
            cs.post_gamma_blue.set_number(post_gamma_blue)
            self.save_state()
            self.reemit_frame_signal.send()

    def on_cs_post_gamma_green(self, post_gamma_green):
        state, cs = self.get_state(), self.get_control_sheet()
        model_state = state.model_state
        if model_state is not None:
            cfg = cs.post_gamma_green.get_config()
            post_gamma_green = model_state.post_gamma_green = float(np.clip(post_gamma_green, cfg.min, cfg.max))
            cs.post_gamma_green.set_number(post_gamma_green)
            self.save_state()
            self.reemit_frame_signal.send()

    def on_cs_two_pass(self, two_pass):
        state, cs = self.get_state(), self.get_control_sheet()
        model_state = state.model_state
        if model_state is not None:
            model_state.two_pass = two_pass
            self.save_state()
            self.reemit_frame_signal.send()

    def on_tick(self):
        state, cs = self.get_state(), self.get_control_sheet()

        if self.dfm_model_initializer is not None:
            events = self.dfm_model_initializer.process_events()

            if events.prev_status_downloading:
                self.set_busy(True)
                cs.model_dl_progress.disable()

            if events.new_status_downloading:
                self.set_busy(False)
                cs.model_dl_progress.enable()
                cs.model_dl_progress.set_config( lib_csw.Progress.Config(title='@FaceSwapDFM.downloading_model') )
                cs.model_dl_progress.set_progress(0)

            elif events.new_status_initialized:
                self.dfm_model = events.dfm_model
                self.dfm_model_initializer = None

                # Portable builds omit pip and the optional installer.
                if self.dfm_model.can_use_tensorrt() and (
                        (Path(__file__).resolve().parents[3] / self._installer).is_file()
                        or find_spec('tensorrt_bindings') is not None):
                    cs.engine.enable()
                    cs.engine.set_choices(self._engines)
                    cs.engine.call_on_selected(self.on_cs_engine)
                    cs.engine.select(int(state.model_state.use_tensorrt))

                model_width, model_height = self.dfm_model.get_input_res()

                cs.model_info_label.enable()
                cs.model_info_label.set_config( lib_csw.InfoLabel.Config(info_icon=True,
                                                    info_lines=[f'@FaceSwapDFM.model_information',
                                                                '',
                                                                f'@FaceSwapDFM.filename',
                                                                f'{self.dfm_model.get_model_path().name}',
                                                                '',
                                                                f'@FaceSwapDFM.resolution',
                                                                f'{model_width}x{model_height}']) )

                cs.swap_all_faces.enable()
                cs.swap_all_faces.set_flag( state.model_state.swap_all_faces if state.model_state.swap_all_faces is not None else False)

                if self.dfm_model.has_morph_value():
                    cs.morph_factor.enable()
                    cs.morph_factor.set_config(lib_csw.Number.Config(min=0, max=1, step=0.01, decimals=2, allow_instant_update=True))
                    cs.morph_factor.set_number(state.model_state.morph_factor if state.model_state.morph_factor is not None else 0.75)

                cs.presharpen_amount.enable()
                cs.presharpen_amount.set_config(lib_csw.Number.Config(min=0, max=10, step=0.1, decimals=1, allow_instant_update=True))
                cs.presharpen_amount.set_number(state.model_state.presharpen_amount if state.model_state.presharpen_amount is not None else 0)

                cs.pre_gamma_red.enable()
                cs.pre_gamma_red.set_config(lib_csw.Number.Config(min=0.01, max=4, step=0.01, decimals=2, allow_instant_update=True))
                cs.pre_gamma_red.set_number(state.model_state.pre_gamma_red if state.model_state.pre_gamma_red is not None else 1)

                cs.pre_gamma_green.enable()
                cs.pre_gamma_green.set_config(lib_csw.Number.Config(min=0.01, max=4, step=0.01, decimals=2, allow_instant_update=True))
                cs.pre_gamma_green.set_number(state.model_state.pre_gamma_green if state.model_state.pre_gamma_green is not None else 1)

                cs.pre_gamma_blue.enable()
                cs.pre_gamma_blue.set_config(lib_csw.Number.Config(min=0.010, max=4, step=0.01, decimals=2, allow_instant_update=True))
                cs.pre_gamma_blue.set_number(state.model_state.pre_gamma_blue if state.model_state.pre_gamma_blue is not None else 1)

                cs.post_gamma_red.enable()
                cs.post_gamma_red.set_config(lib_csw.Number.Config(min=0.010, max=4, step=0.01, decimals=2, allow_instant_update=True))
                cs.post_gamma_red.set_number(state.model_state.post_gamma_red if state.model_state.post_gamma_red is not None else 1)

                cs.post_gamma_blue.enable()
                cs.post_gamma_blue.set_config(lib_csw.Number.Config(min=0.010, max=4, step=0.01, decimals=2, allow_instant_update=True))
                cs.post_gamma_blue.set_number(state.model_state.post_gamma_blue if state.model_state.post_gamma_blue is not None else 1)

                cs.post_gamma_green.enable()
                cs.post_gamma_green.set_config(lib_csw.Number.Config(min=0.010, max=4, step=0.01, decimals=2, allow_instant_update=True))
                cs.post_gamma_green.set_number(state.model_state.post_gamma_green if state.model_state.post_gamma_green is not None else 1)

                cs.two_pass.enable()
                cs.two_pass.set_flag(state.model_state.two_pass if state.model_state.two_pass is not None else False)

                self.set_busy(False)
                self._reemit_after_load()

            elif events.new_status_error:
                self.set_busy(False)
                cs.model_dl_error.enable()
                cs.model_dl_error.set_error(events.error)

            if events.download_progress is not None:
                cs.model_dl_progress.set_progress(events.download_progress)

        if self._engine_job is not None:
            if not self._engine_job.done():
                time.sleep(0.01)
                return
            self._finish_engine()

        if self.can_process_frame():
            self.start_profile_timing()

            bcd = self.bc_in.read(timeout=0.005)
            if bcd is not None:
                bcd.assign_weak_heap(self.weak_heap)

                model_state = state.model_state
                dfm_model = self.dfm_model
                if all_is_not_None(dfm_model, model_state):

                    for i, fsi in enumerate(bcd.get_face_swap_info_list()):
                        if not model_state.swap_all_faces and model_state.face_id != i:
                            continue

                        face_align_image = bcd.get_image(fsi.face_align_image_name)
                        if face_align_image is not None:

                            pre_gamma_red = model_state.pre_gamma_red
                            pre_gamma_green = model_state.pre_gamma_green
                            pre_gamma_blue = model_state.pre_gamma_blue
                            post_gamma_red = model_state.post_gamma_red
                            post_gamma_blue = model_state.post_gamma_blue
                            post_gamma_green = model_state.post_gamma_green

                            fai_ip = ImageProcessor(face_align_image)
                            if model_state.presharpen_amount != 0:
                                fai_ip.gaussian_sharpen(sigma=1.0, power=model_state.presharpen_amount)

                            if pre_gamma_red != 1.0 or pre_gamma_green != 1.0 or pre_gamma_blue != 1.0:
                                fai_ip.gamma(pre_gamma_red, pre_gamma_green, pre_gamma_blue)
                            face_align_image = fai_ip.get_image('HWC')

                            post_gamma = (post_gamma_red, post_gamma_blue, post_gamma_green) != (1., 1., 1.)
                            on_device = None
                            if self.inline_merger is not None and not post_gamma and len(bcd.get_face_swap_info_list()) == 1:
                                on_device = self.inline_merger.prepare(bcd, fsi, self.active_device)
                            celeb_face, celeb_face_mask_img, face_align_mask_img = dfm_model.convert(
                                face_align_image, morph_factor=model_state.morph_factor, two_pass=model_state.two_pass,
                                on_device=on_device)
                            celeb_face, celeb_face_mask_img, face_align_mask_img = celeb_face[0], celeb_face_mask_img[0], face_align_mask_img[0]

                            if post_gamma:
                                celeb_face = ImageProcessor(celeb_face).gamma(post_gamma_red, post_gamma_blue, post_gamma_green).get_image('HWC')

                            fsi.face_align_mask_name = f'{fsi.face_align_image_name}_mask'
                            fsi.face_swap_image_name = f'{fsi.face_align_image_name}_swapped'
                            fsi.face_swap_mask_name  = f'{fsi.face_swap_image_name}_mask'

                            bcd.set_image(fsi.face_align_mask_name, face_align_mask_img)
                            bcd.set_image(fsi.face_swap_image_name, celeb_face)
                            bcd.set_image(fsi.face_swap_mask_name, celeb_face_mask_img)

                self.stop_profile_timing()
                self.bc_out.write(bcd)

class Sheet:
    class Host(lib_csw.Sheet.Host):
        def __init__(self):
            super().__init__()
            self.model = lib_csw.DynamicSingleSwitch.Client()
            self.model_info_label = lib_csw.InfoLabel.Client()
            self.model_dl_progress = lib_csw.Progress.Client()
            self.model_dl_error = lib_csw.Error.Client()
            self.device = lib_csw.DynamicSingleSwitch.Client()
            self.engine = lib_csw.DynamicSingleSwitch.Client()
            self.swap_all_faces = lib_csw.Flag.Client()
            self.face_id = lib_csw.Number.Client()
            self.morph_factor = lib_csw.Number.Client()
            self.presharpen_amount = lib_csw.Number.Client()
            self.pre_gamma_red = lib_csw.Number.Client()
            self.pre_gamma_green = lib_csw.Number.Client()
            self.pre_gamma_blue = lib_csw.Number.Client()
            self.post_gamma_red = lib_csw.Number.Client()
            self.post_gamma_blue = lib_csw.Number.Client()
            self.post_gamma_green = lib_csw.Number.Client()
            self.two_pass = lib_csw.Flag.Client()

    class Worker(lib_csw.Sheet.Worker):
        def __init__(self):
            super().__init__()
            self.model = lib_csw.DynamicSingleSwitch.Host()
            self.model_info_label = lib_csw.InfoLabel.Host()
            self.model_dl_progress = lib_csw.Progress.Host()
            self.model_dl_error = lib_csw.Error.Host()
            self.device = lib_csw.DynamicSingleSwitch.Host()
            self.engine = lib_csw.DynamicSingleSwitch.Host()
            self.swap_all_faces = lib_csw.Flag.Host()
            self.face_id = lib_csw.Number.Host()
            self.morph_factor = lib_csw.Number.Host()
            self.presharpen_amount = lib_csw.Number.Host()
            self.pre_gamma_red = lib_csw.Number.Host()
            self.pre_gamma_green = lib_csw.Number.Host()
            self.pre_gamma_blue = lib_csw.Number.Host()
            self.post_gamma_red = lib_csw.Number.Host()
            self.post_gamma_blue = lib_csw.Number.Host()
            self.post_gamma_green = lib_csw.Number.Host()
            self.two_pass = lib_csw.Flag.Host()

class ModelState(BackendWorkerState):
    use_tensorrt : bool = False
    swap_all_faces : bool = None
    face_id : int = None
    morph_factor : float = None
    presharpen_amount : float = None
    pre_gamma_red : float = None
    pre_gamma_blue : float = None
    pre_gamma_green: float = None
    post_gamma_red : float = None
    post_gamma_blue : float = None
    post_gamma_green : float = None
    two_pass : bool = None

class WorkerState(BackendWorkerState):
    def __init__(self):
        super().__init__()
        self.device = None
        self.model : DFLive.DFMModelInfo = None
        self.models_state : Dict[str, ModelState] = {}
        self.model_state : ModelState = None
