import cv2
import numexpr as ne
import numpy as np
from localization import L
from modelhub.runtime import DeviceSpec, device_family, torch_devices
from modelhub.workspace import find_model
from xlib import appargs
from xlib import avecl as lib_cl
from xlib import os as lib_os
from xlib.image import ImageProcessor
from xlib.image import color_transfer as lib_ct
from xlib.mp import csw as lib_csw
from xlib.python import all_is_not_None

from .BackendBase import (BackendConnection, BackendDB, BackendHost,
                          BackendSignal, BackendWeakHeap, BackendWorker,
                          BackendWorkerState, MergedFrameFormat)


def _merge_args(state, fsi, frame, aligned, source, landmarks, face, celeb, last):
    h, w = aligned.shape[:2]
    height, width = frame.shape[:2]
    mat = fsi.image_to_align_uni_mat.invert()
    mat = mat.source_translated(-state.face_x_offset, -state.face_y_offset)
    mat = mat.source_scaled_around_center(state.face_scale, state.face_scale)
    return (frame, fsi.face_resolution, aligned, source, landmarks, face, celeb,
            mat.to_exact_mat(w, h, width, height), width, height, last)


def _torch_merge(merger, state, fmt, args, *, visibility=None):
    return merger.merge(state, *args, visibility=visibility, output_uint8=fmt != MergedFrameFormat.FLOAT32,
                        round_uint8=fmt == MergedFrameFormat.UINT8_ROUNDED)


class DFMMerger:
    """Use the last settings published by FaceMerger in the DFM process."""

    def __init__(self, settings):
        self.settings = settings
        self.revision = 0
        self.plan = None
        self.merger = None
        self._frame = None

    def _read_frame(self, bcd):
        name = bcd.get_frame_image_name()
        shape, dtype = bcd.get_image_shape_dtype(name)
        if dtype != np.uint8:
            return bcd.get_image(name)

        # The inline merge completes its GPU work before the next frame.
        # Copy the heap snapshot straight into reusable pinned host storage.
        if self._frame is None or self._frame.shape != shape:
            import torch
            try:
                self._frame = torch.empty(shape, dtype=torch.uint8, pin_memory=True).numpy()
            except RuntimeError:
                self._frame = np.empty(shape, dtype=dtype)
        return bcd.get_image(name, out=memoryview(self._frame).cast('B'))

    def prepare(self, bcd, fsi, device):
        revision = self.settings.get_write_id()
        if revision != self.revision:
            self.plan = self.settings.get_by_id(revision)
            self.revision = revision
        if self.plan is None or self.plan[0] != device:
            self.merger = None
            return None
        if fsi.image_to_align_uni_mat is None:
            return None

        _, fmt, state, path = self.plan
        if self.merger is None:
            from modelhub.torch.merger import TorchMerger
            self.merger = TorchMerger(device)
        try:
            self.merger.set_occlusion(path)
        except Exception:
            # The file may have moved since selection. The ordinary
            # worker still owns the loaded model for this revision.
            self.plan = self.merger = None
            return None

        def merge(source, face, celeb):
            # Only XSeg benefits consistently from overlapping the queued DFM
            # and the background copy. Keep the lighter mask in the merge graph.
            prepared = None
            if path is not None and self.merger.occlusion.xseg:
                prepared = self.merger.start_occlusion(bcd.get_image(fsi.face_align_image_name))
            frame = self._read_frame(bcd)
            if prepared is None:
                aligned, visibility = bcd.get_image(fsi.face_align_image_name), None
            else:
                aligned, visibility = prepared
            landmarks = bcd.get_image(fsi.face_align_lmrks_mask_name)
            if frame is None or aligned is None:
                return
            args = _merge_args(state, fsi, frame, aligned, source, landmarks, face, celeb, True)
            result = _torch_merge(self.merger, state, fmt, args, visibility=visibility)
            bcd.set_image(f'{bcd.get_frame_image_name()}_merged', result)
            bcd.merge_revision = revision

        return merge


class FaceMerger(BackendHost):

    def __init__(self, weak_heap : BackendWeakHeap, reemit_frame_signal : BackendSignal, bc_in : BackendConnection, bc_out  : BackendConnection, backend_db : BackendDB = None, *, merge_settings=None, occlusion_models_path=None):
        super().__init__(backend_db=backend_db,
                         sheet_cls=Sheet,
                         worker_cls=FaceMergerWorker,
                         worker_state_cls=WorkerState,
                         worker_start_args=[weak_heap, reemit_frame_signal, bc_in, bc_out, merge_settings, occlusion_models_path])

    def get_control_sheet(self) -> 'Sheet.Host': return super().get_control_sheet()

class FaceMergerWorker(BackendWorker):
    merge_settings = None

    def get_state(self) -> 'WorkerState': return super().get_state()
    def get_control_sheet(self) -> 'Sheet.Worker': return super().get_control_sheet()

    def on_start(self, weak_heap : BackendWeakHeap, reemit_frame_signal : BackendSignal, bc_in : BackendConnection, bc_out : BackendConnection, merge_settings=None, occlusion_models_path=None):
        self.weak_heap = weak_heap
        self.reemit_frame_signal = reemit_frame_signal
        self.bc_in = bc_in
        self.bc_out = bc_out
        self.out_merged_frame = None
        self.merge_settings = merge_settings
        self.occlusion_models_path = occlusion_models_path
        self._occlusion_download = None
        self._last_settings = None
        if merge_settings is not None:
            merge_settings.write(None)

        lib_os.set_timer_resolution(1)

        state, cs = self.get_state(), self.get_control_sheet()
        cs.device.call_on_selected(self.on_cs_device)
        cs.face_x_offset.call_on_number(self.on_cs_face_x_offset)
        cs.face_y_offset.call_on_number(self.on_cs_face_y_offset)
        cs.face_scale.call_on_number(self.on_cs_face_scale)

        cs.face_mask_source.call_on_flag(self.on_cs_face_mask_source)
        cs.face_mask_celeb.call_on_flag(self.on_cs_face_mask_celeb)
        cs.face_mask_lmrks.call_on_flag(self.on_cs_face_mask_lmrks)

        cs.face_mask_erode.call_on_number(self.on_cs_mask_erode)
        cs.face_mask_blur.call_on_number(self.on_cs_mask_blur)

        cs.color_compression.call_on_number(self.on_cs_color_compression)
        cs.face_opacity.call_on_number(self.on_cs_face_opacity)


        opencl = [] if appargs.get_arg_str('DFL_DEVICE') == 'CPU' else lib_cl.get_available_devices_info()
        self.set_device_choices(torch_devices() + ['CPU'] + opencl, state, default='CPU')

    def on_cs_device(self, idxs, device : lib_cl.DeviceInfo):
        state, cs = self.get_state(), self.get_control_sheet()
        if device is not None and self.active_device == device:
            if isinstance(device, DeviceSpec):
                from modelhub.torch.merger import TorchMerger
                self.torch_merger = TorchMerger(device)
                if self.occlusion_models_path is not None:
                    cs.occlusion.call_on_selected(self.on_cs_occlusion)
                    cs.occlusion.enable()
                    cs.occlusion.set_choices(['occluder.onnx', 'xseg_2.onnx'], ['Occluder', 'XSeg 2'],
                                             none_choice_name='@QFaceMerger.off')
                    cs.occlusion.select(state.occlusion)
            elif device != 'CPU':
                dev = lib_cl.get_device(device)
                dev.set_target_memory_usage(mb=512)
                lib_cl.set_default_device(dev)

            cs.face_x_offset.enable()
            cs.face_x_offset.set_config(lib_csw.Number.Config(min=-0.5, max=0.5, step=0.001, decimals=3, allow_instant_update=True))
            cs.face_x_offset.set_number(state.face_x_offset if state.face_x_offset is not None else 0.0)

            cs.face_y_offset.enable()
            cs.face_y_offset.set_config(lib_csw.Number.Config(min=-0.5, max=0.5, step=0.001, decimals=3, allow_instant_update=True))
            cs.face_y_offset.set_number(state.face_y_offset if state.face_y_offset is not None else 0.0)

            cs.face_scale.enable()
            cs.face_scale.set_config(lib_csw.Number.Config(min=0.5, max=1.5, step=0.01, decimals=2, allow_instant_update=True))
            cs.face_scale.set_number(state.face_scale if state.face_scale is not None else 1.0)

            cs.face_mask_source.enable()
            cs.face_mask_source.set_flag(state.face_mask_source if state.face_mask_source is not None else True)
            cs.face_mask_celeb.enable()
            cs.face_mask_celeb.set_flag(state.face_mask_celeb if state.face_mask_celeb is not None else True)
            cs.face_mask_lmrks.enable()
            cs.face_mask_lmrks.set_flag(state.face_mask_lmrks if state.face_mask_lmrks is not None else False)

            cs.face_mask_erode.enable()
            cs.face_mask_erode.set_config(lib_csw.Number.Config(min=-400, max=400, step=1, decimals=0, allow_instant_update=True))
            cs.face_mask_erode.set_number(state.face_mask_erode if state.face_mask_erode is not None else 5.0)

            cs.face_mask_blur.enable()
            cs.face_mask_blur.set_config(lib_csw.Number.Config(min=0, max=400, step=1, decimals=0, allow_instant_update=True))
            cs.face_mask_blur.set_number(state.face_mask_blur if state.face_mask_blur is not None else 25.0)

            cs.color_transfer.call_on_selected(self.on_cs_color_transfer)
            cs.color_transfer.enable()
            cs.color_transfer.set_choices(['none','rct'])
            cs.color_transfer.select(state.color_transfer if state.color_transfer is not None else 'rct')

            cs.interpolation.call_on_selected(self.on_cs_interpolation)
            cs.interpolation.enable()
            cs.interpolation.set_choices(['bilinear','bicubic','lanczos4'], none_choice_name=None)
            cs.interpolation.select(state.interpolation if state.interpolation is not None else 'bilinear')

            cs.color_compression.enable()
            cs.color_compression.set_config(lib_csw.Number.Config(min=0.0, max=127.0, step=0.1, decimals=1, allow_instant_update=True))
            cs.color_compression.set_number(state.color_compression if state.color_compression is not None else 1.0)

            cs.face_opacity.enable()
            cs.face_opacity.set_config(lib_csw.Number.Config(min=0.0, max=1.0, step=0.01, decimals=2, allow_instant_update=True))
            cs.face_opacity.set_number(state.face_opacity if state.face_opacity is not None else 1.0)
        else:
            self.change_device(device)

    def on_cs_face_x_offset(self, face_x_offset):
        state, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.face_x_offset.get_config()
        face_x_offset = state.face_x_offset = float(np.clip(face_x_offset, cfg.min, cfg.max))
        cs.face_x_offset.set_number(face_x_offset)
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_face_y_offset(self, face_y_offset):
        state, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.face_y_offset.get_config()
        face_y_offset = state.face_y_offset = float(np.clip(face_y_offset, cfg.min, cfg.max))
        cs.face_y_offset.set_number(face_y_offset)
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_face_scale(self, face_scale):
        state, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.face_scale.get_config()
        face_scale = state.face_scale = float(np.clip(face_scale, cfg.min, cfg.max))
        cs.face_scale.set_number(face_scale)
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_face_mask_source(self, face_mask_source):
        state, cs = self.get_state(), self.get_control_sheet()
        state.face_mask_source = face_mask_source
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_face_mask_celeb(self, face_mask_celeb):
        state, cs = self.get_state(), self.get_control_sheet()
        state.face_mask_celeb = face_mask_celeb
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_face_mask_lmrks(self, face_mask_lmrks):
        state, cs = self.get_state(), self.get_control_sheet()
        state.face_mask_lmrks = face_mask_lmrks
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_occlusion(self, idx, name):
        cs = self.get_control_sheet()
        if self._occlusion_download is not None:
            self._occlusion_download.cancel()
            self._occlusion_download = None
            cs.occlusion_progress.disable()
        cs.occlusion_error.set_error(None)
        path = find_model(self.occlusion_models_path, name) if name else None
        if name and path is None:
            from modelhub.torch.occlusion import download_mask
            # Continue merging without a mask until the selected file is ready.
            self._apply_occlusion(None)
            self._occlusion_download = download_mask(self.occlusion_models_path / name)
            cs.occlusion_progress.enable()
            cs.occlusion_progress.set_config(lib_csw.Progress.Config(title='@FaceSwapDFM.downloading_model'))
            cs.occlusion_progress.set_progress(0)
        else:
            self._apply_occlusion(path)

    def _apply_occlusion(self, path):
        name = path.name if path else None
        state, cs = self.get_state(), self.get_control_sheet()
        try:
            self.torch_merger.set_occlusion(path)
        except Exception:
            # A missing or invalid optional model must leave the live merger usable.
            cs.occlusion.unselect()
            cs.occlusion_error.set_error(L('@QFaceMerger.occlusion_error').format(name))
            return
        state.occlusion = name
        self.save_state()
        self.reemit_frame_signal.send()

    def _poll_occlusion_download(self, cs):
        download = self._occlusion_download
        name = cs.occlusion.get_selected_choice()
        if download.get_error() is not None:
            cs.occlusion.unselect()
            cs.occlusion_error.set_error(L('@QFaceMerger.download_error').format(name))
        elif download.get_progress() == 100:
            self._occlusion_download = None
            cs.occlusion_progress.disable()
            self._apply_occlusion(self.occlusion_models_path / name if name else None)
        else:
            cs.occlusion_progress.set_progress(download.get_progress())

    def on_cs_mask_erode(self, face_mask_erode):
        state, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.face_mask_erode.get_config()
        face_mask_erode = state.face_mask_erode = int(np.clip(face_mask_erode, cfg.min, cfg.max))
        cs.face_mask_erode.set_number(face_mask_erode)
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_mask_blur(self, face_mask_blur):
        state, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.face_mask_blur.get_config()
        face_mask_blur = state.face_mask_blur = int(np.clip(face_mask_blur, cfg.min, cfg.max))
        cs.face_mask_blur.set_number(face_mask_blur)
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_color_transfer(self, idx, color_transfer):
        state, cs = self.get_state(), self.get_control_sheet()
        state.color_transfer = color_transfer
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_interpolation(self, idx, interpolation):
        state, cs = self.get_state(), self.get_control_sheet()
        state.interpolation = interpolation
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_color_compression(self, color_compression):
        state, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.color_compression.get_config()
        color_compression = state.color_compression = float(np.clip(color_compression, cfg.min, cfg.max))
        cs.color_compression.set_number(color_compression)
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_face_opacity(self, face_opacity):
        state, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.face_opacity.get_config()
        face_opacity = state.face_opacity = float(np.clip(face_opacity, cfg.min, cfg.max))
        cs.face_opacity.set_number(face_opacity)
        self.save_state()
        self.reemit_frame_signal.send()

    _cpu_interp = {'bilinear' : ImageProcessor.Interpolation.LINEAR,
                   'bicubic'  : ImageProcessor.Interpolation.CUBIC,
                   'lanczos4' : ImageProcessor.Interpolation.LANCZOS4}
    def _merge_on_cpu(self, frame_image, face_resolution, face_align_img, face_align_mask_img, face_align_lmrks_mask_img, face_swap_img, face_swap_mask_img, aligned_to_source_uni_mat, frame_width, frame_height, do_color_compression ):
        state = self.get_state()

        interpolation = self._cpu_interp[state.interpolation]

        frame_image = ImageProcessor(frame_image).to_ufloat32().get_image('HWC')

        masks = []
        if state.face_mask_source:
            masks.append( ImageProcessor(face_align_mask_img).to_ufloat32().get_image('HW') )
        if state.face_mask_celeb:
            masks.append( ImageProcessor(face_swap_mask_img).to_ufloat32().get_image('HW') )
        if state.face_mask_lmrks:
            masks.append( ImageProcessor(face_align_lmrks_mask_img).to_ufloat32().get_image('HW') )

        masks_count = len(masks)
        if masks_count == 0:
            face_mask = np.ones(shape=(face_resolution, face_resolution), dtype=np.float32)
        else:
            face_mask = masks[0]
            for i in range(1, masks_count):
                face_mask *= masks[i]

        # Combine face mask
        face_mask = ImageProcessor(face_mask).erode_blur(state.face_mask_erode, state.face_mask_blur, fade_to_border=True).get_image('HWC')
        frame_face_mask = ImageProcessor(face_mask).warp_affine(aligned_to_source_uni_mat, frame_width, frame_height).clip2( (1.0/255.0), 0.0, 1.0, 1.0).get_image('HWC')

        face_swap_ip = ImageProcessor(face_swap_img).to_ufloat32()

        if state.color_transfer == 'rct':            
            face_swap_img = face_swap_ip.rct(like=face_align_img, mask=face_mask, like_mask=face_mask)

        frame_face_swap_img = face_swap_ip.warp_affine(aligned_to_source_uni_mat, frame_width, frame_height, interpolation=interpolation).get_image('HWC')

        # Combine final frame
        opacity = np.float32(state.face_opacity)
        one_f = np.float32(1.0)
        if opacity == 1.0:
            out_merged_frame = ne.evaluate('frame_image*(one_f-frame_face_mask) + frame_face_swap_img*frame_face_mask')
        else:
            out_merged_frame = ne.evaluate('frame_image*(one_f-frame_face_mask) + frame_image*frame_face_mask*(one_f-opacity) + frame_face_swap_img*frame_face_mask*opacity')

        if do_color_compression and state.color_compression != 0:
            color_compression = max(4, (127.0 - state.color_compression) )
            out_merged_frame *= color_compression
            np.floor(out_merged_frame, out=out_merged_frame)
            out_merged_frame /= color_compression
            out_merged_frame += 2.0 / color_compression

        return out_merged_frame

    _gpu_interp = {'bilinear' : lib_cl.EInterpolation.LINEAR,
                   'bicubic'  : lib_cl.EInterpolation.CUBIC,
                   'lanczos4' : lib_cl.EInterpolation.LANCZOS4}

    _n_mask_multiply_op_text = [ f"float X = {'*'.join([f'(((float)I{i}) / 255.0)' for i in range(n)])}; O = (X <= 0.5 ? 0 : 1);" for n in range(5) ]

    def _merge_on_gpu(self, frame_image, face_resolution, face_align_img, face_align_mask_img, face_align_lmrks_mask_img, face_swap_img, face_swap_mask_img, aligned_to_source_uni_mat, frame_width, frame_height, do_color_compression ):
        state = self.get_state()
        interpolation = self._gpu_interp[state.interpolation]

        masks = []
        if state.face_mask_source:
            masks.append( lib_cl.Tensor.from_value(face_align_mask_img) )
        if state.face_mask_celeb:
            masks.append( lib_cl.Tensor.from_value(face_swap_mask_img) )
        if state.face_mask_lmrks:
            masks.append( lib_cl.Tensor.from_value(face_align_lmrks_mask_img) )

        masks_count = len(masks)
        if masks_count == 0:
            face_mask_t = lib_cl.Tensor(shape=(face_resolution, face_resolution), dtype=np.float32, initializer=lib_cl.InitConst(1.0))
        else:
            face_mask_t = lib_cl.any_wise(FaceMergerWorker._n_mask_multiply_op_text[masks_count], *masks, dtype=np.uint8).transpose( (2,0,1) )

        face_mask_t = lib_cl.binary_morph(face_mask_t, state.face_mask_erode, state.face_mask_blur, fade_to_border=True, dtype=np.float32)
        face_swap_img_t  = lib_cl.Tensor.from_value(face_swap_img ).transpose( (2,0,1), op_text='O = ((O_TYPE)I) / 255.0', dtype=np.float32)

        if state.color_transfer == 'rct':
            face_align_img_t = lib_cl.Tensor.from_value(face_align_img).transpose( (2,0,1), op_text='O = ((O_TYPE)I) / 255.0', dtype=np.float32)
            face_swap_img_t = lib_cl.rct(face_swap_img_t, face_align_img_t, target_mask_t=face_mask_t, source_mask_t=face_mask_t)

        frame_face_mask_t     = lib_cl.remap_np_affine(face_mask_t,     aligned_to_source_uni_mat, interpolation=lib_cl.EInterpolation.LINEAR, output_size=(frame_height, frame_width), post_op_text='O = (O <= (1.0/255.0) ? 0.0 : O > 1.0 ? 1.0 : O);' )
        frame_face_swap_img_t = lib_cl.remap_np_affine(face_swap_img_t, aligned_to_source_uni_mat, interpolation=interpolation, output_size=(frame_height, frame_width), post_op_text='O = clamp(O, 0.0, 1.0);' )

        frame_image_t = lib_cl.Tensor.from_value(frame_image).transpose( (2,0,1), op_text='O = ((float)I) / 255.0;' if frame_image.dtype == np.uint8 else None,
                                                                                  dtype=np.float32 if frame_image.dtype == np.uint8 else None)

        opacity = state.face_opacity
        if opacity == 1.0:
            frame_final_t = lib_cl.any_wise('O = I0*(1.0-I1) + I2*I1', frame_image_t, frame_face_mask_t, frame_face_swap_img_t, dtype=np.float32)
        else:
            frame_final_t = lib_cl.any_wise('O = I0*(1.0-I1) + I0*I1*(1.0-I3) + I2*I1*I3', frame_image_t, frame_face_mask_t, frame_face_swap_img_t, np.float32(opacity), dtype=np.float32)

        if do_color_compression and state.color_compression != 0:
            color_compression = max(4, (127.0 - state.color_compression) )
            frame_final_t = lib_cl.any_wise('O = ( floor(I0 * I1) / I1 ) + (2.0 / I1);', frame_final_t, np.float32(color_compression))

        return frame_final_t.transpose( (1,2,0) ).np()

    def _accept_dfm_merge(self, bcd, state):
        # Worker settings can change while the frame is in flight. Only use
        # a result for the current revision and an unmodified source frame.
        device = self.active_device or state.device
        fmt = self.bc_out.get_merged_format()
        eligible = (not bcd.frame_adjusted and fmt != MergedFrameFormat.FLOAT32
                    and isinstance(device, DeviceSpec) and device_family(device) == 'NVIDIA'
                    and self.torch_merger.device.type == 'cuda' and state.interpolation == 'bilinear')
        key = (device, fmt, vars(state).copy()) if eligible else None
        if key != self._last_settings:
            mask = self.torch_merger.occlusion if eligible else None
            path = mask.path if mask is not None else None
            self.merge_settings.write((device, fmt, state, path) if eligible else None)
            self._last_settings = key
        return eligible and bcd.merge_revision == self.merge_settings.get_write_id()

    def on_stop(self):
        if self._occlusion_download is not None:
            self._occlusion_download.cancel()
        if self.merge_settings is not None:
            self.merge_settings.write(None)

    def on_tick(self):
        state, cs = self.get_state(), self.get_control_sheet()

        if self._occlusion_download is not None:
            self._poll_occlusion_download(cs)

        if self.can_process_frame():
            self.start_profile_timing()

            bcd = self.bc_in.read(timeout=0.005)
            if bcd is not None:
                bcd.assign_weak_heap(self.weak_heap)

                frame_image_name = bcd.get_frame_image_name()
                if self.merge_settings is not None and self._accept_dfm_merge(bcd, state):
                    bcd.set_merged_image_name(f'{frame_image_name}_merged')
                    self.stop_profile_timing()
                    self.bc_out.write(bcd)
                    return

                fsi_list = bcd.get_face_swap_info_list()
                merged_frame = bcd.get_image(frame_image_name) if fsi_list else None

                if merged_frame is not None:
                    fsi_list_len = len(fsi_list)
                    has_merged_faces = False

                    for fsi_id, fsi in enumerate(fsi_list):

                        face_anim_img             = bcd.get_image(fsi.face_anim_image_name)
                        if face_anim_img is not None:
                            has_merged_faces = True
                            merged_frame = face_anim_img
                        else:

                            image_to_align_uni_mat = fsi.image_to_align_uni_mat
                            face_resolution        = fsi.face_resolution

                            face_align_img            = bcd.get_image(fsi.face_align_image_name)
                            face_align_lmrks_mask_img = bcd.get_image(fsi.face_align_lmrks_mask_name)
                            face_align_mask_img       = bcd.get_image(fsi.face_align_mask_name)
                            face_swap_img             = bcd.get_image(fsi.face_swap_image_name)
                            face_swap_mask_img        = bcd.get_image(fsi.face_swap_mask_name)

                            if all_is_not_None(face_resolution, face_align_img, face_align_mask_img, face_swap_img, face_swap_mask_img, image_to_align_uni_mat):
                                has_merged_faces = True
                                args = _merge_args(state, fsi, merged_frame, face_align_img, face_align_mask_img,
                                                   face_align_lmrks_mask_img, face_swap_img, face_swap_mask_img,
                                                   fsi_id == fsi_list_len-1)
                                device = self.active_device or state.device
                                if isinstance(device, DeviceSpec):
                                    fmt = self.bc_out.get_merged_format()
                                    merged_frame = _torch_merge(self.torch_merger, state, fmt, args)
                                elif device == 'CPU':
                                    merged_frame = self._merge_on_cpu(*args)
                                else:
                                    merged_frame = self._merge_on_gpu(*args)

                    if has_merged_faces:
                        merged_image_name = f'{frame_image_name}_merged'
                        bcd.set_merged_image_name(merged_image_name)
                        bcd.set_image(merged_image_name, merged_frame)

                self.stop_profile_timing()
                self.bc_out.write(bcd)


class Sheet:
    class Host(lib_csw.Sheet.Host):
        def __init__(self):
            super().__init__()
            self.device = lib_csw.DynamicSingleSwitch.Client()
            self.face_x_offset = lib_csw.Number.Client()
            self.face_y_offset = lib_csw.Number.Client()
            self.face_scale = lib_csw.Number.Client()
            self.face_mask_source = lib_csw.Flag.Client()
            self.face_mask_celeb = lib_csw.Flag.Client()
            self.face_mask_lmrks = lib_csw.Flag.Client()
            self.occlusion = lib_csw.DynamicSingleSwitch.Client()
            self.occlusion_progress = lib_csw.Progress.Client()
            self.occlusion_error = lib_csw.Error.Client()

            self.face_mask_x_offset = lib_csw.Number.Client()
            self.face_mask_y_offset = lib_csw.Number.Client()
            self.face_mask_scale = lib_csw.Number.Client()
            self.face_mask_erode = lib_csw.Number.Client()
            self.face_mask_blur = lib_csw.Number.Client()
            self.color_transfer = lib_csw.DynamicSingleSwitch.Client()
            self.interpolation = lib_csw.DynamicSingleSwitch.Client()
            self.color_compression = lib_csw.Number.Client()
            self.face_opacity = lib_csw.Number.Client()

    class Worker(lib_csw.Sheet.Worker):
        def __init__(self):
            super().__init__()
            self.device = lib_csw.DynamicSingleSwitch.Host()
            self.face_x_offset = lib_csw.Number.Host()
            self.face_y_offset = lib_csw.Number.Host()
            self.face_scale = lib_csw.Number.Host()
            self.face_mask_source = lib_csw.Flag.Host()
            self.face_mask_celeb = lib_csw.Flag.Host()
            self.face_mask_lmrks = lib_csw.Flag.Host()
            self.occlusion = lib_csw.DynamicSingleSwitch.Host()
            self.occlusion_progress = lib_csw.Progress.Host()
            self.occlusion_error = lib_csw.Error.Host()

            self.face_mask_erode = lib_csw.Number.Host()
            self.face_mask_blur = lib_csw.Number.Host()
            self.color_transfer = lib_csw.DynamicSingleSwitch.Host()
            self.interpolation = lib_csw.DynamicSingleSwitch.Host()

            self.color_compression = lib_csw.Number.Host()
            self.face_opacity = lib_csw.Number.Host()

class WorkerState(BackendWorkerState):
    device : lib_cl.DeviceInfo = None
    face_x_offset : float = None
    face_y_offset : float = None
    face_scale : float = None

    face_mask_source : bool = None
    face_mask_celeb : bool = None
    face_mask_lmrks : bool = None
    occlusion : str = None

    face_mask_erode : int = None
    face_mask_blur : int = None
    color_transfer = None
    interpolation = None
    color_compression : int = None
    face_opacity : float = None

# out_merged_frame = self.out_merged_frame
# if out_merged_frame is None or out_merged_frame.shape[:2] != (frame_height, frame_width):
#     out_merged_frame = self.out_merged_frame = np.empty_like(frame_image, np.float32)
