from pathlib import Path
from typing import Iterator, List, Tuple, Union

import numpy as np
from xlib import onnxruntime as lib_ort
from xlib.image import ImageProcessor
from xlib.net import ThreadFileDownloader
from modelhub.runtime import Device, DeviceSpec, create_session, get_available_devices_info
from modelhub.workspace import dfm_files


class DFMModelInfo:
    def __init__(self, name : str, model_path : Path, url : str = None):
        self._name = name
        self._model_path = model_path
        self._url = url

    def get_name(self) -> str: return self._name
    def get_model_path(self) -> Path: return self._model_path
    def get_url(self) -> Union[str, None]: return self._url

    def __eq__(self, other):
        if self is not None and other is not None and isinstance(self, DFMModelInfo) and isinstance(other, DFMModelInfo):
            return self._name == other._name
        return False

    def __hash__(self):
        return self._name.__hash__()

    def __str__(self):
        return self._name


def get_available_models_info(models_path : Path) -> List[DFMModelInfo]:
    # predefined list of celebs with urls
    dfm_models = [
            DFMModelInfo(name='Albica Johns', model_path=models_path / f'Albica_Johns.dfm', url=rf'https://github.com/iperov/DeepFaceLive/releases/download/ALBICA_JOHNS/Albica_Johns.dfm'),
            DFMModelInfo(name='Amber Song', model_path=models_path / f'Amber_Song.dfm', url=rf'https://github.com/iperov/DeepFaceLive/releases/download/AMBER_SONG/Amber_Song.dfm'),
            DFMModelInfo(name='Ava de Addario', model_path=models_path / f'Ava_de_Addario.dfm', url=rf'https://github.com/iperov/DeepFaceLive/releases/download/AVA_DE_ADDARIO/Ava_de_Addario.dfm'),
            DFMModelInfo(name='Bryan Greynolds', model_path=models_path / f'Bryan_Greynolds.dfm', url=rf'https://github.com/iperov/DeepFaceLive/releases/download/BRYAN_GREYNOLDS/Bryan_Greynolds.dfm'),
            DFMModelInfo(name='David Kovalniy', model_path=models_path / f'David_Kovalniy.dfm', url=rf'https://github.com/iperov/DeepFaceLive/releases/download/DAVID_KOVALNIY/David_Kovalniy.dfm'),
            DFMModelInfo(name='Dean Wiesel', model_path=models_path / f'Dean_Wiesel.dfm', url=rf'https://github.com/iperov/DeepFaceLive/releases/download/DEAN_WIESEL/Dean_Wiesel.dfm'),
            DFMModelInfo(name='Dilraba Dilmurat', model_path=models_path / f'Dilraba_Dilmurat.dfm', url=rf'https://github.com/iperov/DeepFaceLive/releases/download/DILRABA_DILMURAT/Dilraba_Dilmurat.dfm'),
            DFMModelInfo(name='Emily Winston', model_path=models_path / f'Emily_Winston.dfm', url=rf'https://github.com/iperov/DeepFaceLive/releases/download/EMILY_WINSTON/Emily_Winston.dfm'),
            DFMModelInfo(name='Ewon Spice', model_path=models_path / f'Ewon_Spice.dfm', url=rf'https://github.com/iperov/DeepFaceLive/releases/download/EWON_SPICE/Ewon_Spice.dfm'),
            DFMModelInfo(name='Irina Arty', model_path=models_path / f'Irina_Arty.dfm', url=rf'https://github.com/iperov/DeepFaceLive/releases/download/IRINA_ARTY/Irina_Arty.dfm'),
            DFMModelInfo(name='Jackie Chan', model_path=models_path / f'Jackie_Chan.dfm', url=rf'https://github.com/iperov/DeepFaceLive/releases/download/JACKIE_CHAN/Jackie_Chan.dfm'),
            DFMModelInfo(name='Jesse Stat 320', model_path=models_path / f'Jesse_Stat_320.dfm', url=rf'https://github.com/iperov/DeepFaceLive/releases/download/JESSE_STAT/Jesse_Stat_320.dfm'),
            DFMModelInfo(name='Joker', model_path=models_path / f'Joker.dfm', url=rf'https://github.com/iperov/DeepFaceLive/releases/download/JOKER/Joker.dfm'),
            DFMModelInfo(name='Keanu Reeves', model_path=models_path / f'Keanu_Reeves.dfm', url=rf'https://github.com/iperov/DeepFaceLive/releases/download/KEANU_REEVES/Keanu_Reeves.dfm'),
            DFMModelInfo(name='Keanu Reeves 320', model_path=models_path / f'Keanu_Reeves_320.dfm', url=rf'https://github.com/iperov/DeepFaceLive/releases/download/KEANU_REEVES_320/Keanu_Reeves_320.dfm'),
            DFMModelInfo(name='Kim Jarrey', model_path=models_path / f'Kim_Jarrey.dfm', url=rf'https://github.com/iperov/DeepFaceLive/releases/download/KIM_JARREY/Kim_Jarrey.dfm'),
            DFMModelInfo(name='Liu Lice', model_path=models_path / f'Liu_Lice.dfm', url=rf'https://github.com/iperov/DeepFaceLive/releases/download/LIU_LICE/Liu_Lice.dfm'),
            DFMModelInfo(name='Matilda Bobbie', model_path=models_path / f'Matilda_Bobbie.dfm', url=rf'https://github.com/iperov/DeepFaceLive/releases/download/MATILDA_BOBBIE/Matilda_Bobbie.dfm'),
            DFMModelInfo(name='Meggie Merkel', model_path=models_path / f'Meggie_Merkel.dfm', url=rf'https://github.com/iperov/DeepFaceLive/releases/download/MEGGIE_MERKEL/Meggie_Merkel.dfm'),
            DFMModelInfo(name='Millie Park', model_path=models_path / f'Millie_Park.dfm', url=rf'https://github.com/iperov/DeepFaceLive/releases/download/MILLIE_PARK/Millie_Park.dfm'),
            DFMModelInfo(name='Mr. Bean', model_path=models_path / f'Mr_Bean.dfm', url=rf'https://github.com/iperov/DeepFaceLive/releases/download/MR_BEAN/Mr_Bean.dfm'),
            DFMModelInfo(name='Natalie Fatman', model_path=models_path / f'Natalie_Fatman.dfm', url=rf'https://github.com/iperov/DeepFaceLive/releases/download/NATALIE_FATMAN/Natalie_Fatman.dfm'),
            DFMModelInfo(name='Natasha Former', model_path=models_path / f'Natasha_Former.dfm', url=rf'https://github.com/iperov/DeepFaceLive/releases/download/NATASHA_FORMER/Natasha_Former.dfm'),
            DFMModelInfo(name='Nicola Badge', model_path=models_path / f'Nicola_Badge.dfm', url=rf'https://github.com/iperov/DeepFaceLive/releases/download/NICOLA_BADGE/Nicola_Badge.dfm'),
            DFMModelInfo(name='Rob Doe', model_path=models_path / f'Rob_Doe.dfm', url=rf'https://github.com/iperov/DeepFaceLive/releases/download/ROB_DOE/Rob_Doe.dfm'),
            DFMModelInfo(name='Silwan Stillwone', model_path=models_path / f'Silwan_Stillwone.dfm', url=rf'https://github.com/iperov/DeepFaceLive/releases/download/SILWAN_STILLWONE/Silwan_Stillwone.dfm'),
            DFMModelInfo(name='Tina Shift', model_path=models_path / f'Tina_Shift.dfm', url=rf'https://github.com/iperov/DeepFaceLive/releases/download/TINA_SHIFT/Tina_Shift.dfm'),
            DFMModelInfo(name='Tim Chrys', model_path=models_path / f'Tim_Chrys.dfm', url=rf'https://github.com/iperov/DeepFaceLive/releases/download/TIM_CHRYS/Tim_Chrys.dfm'),
            DFMModelInfo(name='Tim Norland', model_path=models_path / f'Tim_Norland.dfm', url=rf'https://github.com/iperov/DeepFaceLive/releases/download/TIM_NORLAND/Tim_Norland.dfm'),
            DFMModelInfo(name='Yohanna Coralson', model_path=models_path / f'Yohanna_Coralson.dfm', url=rf'https://github.com/iperov/DeepFaceLive/releases/download/YOHANNA_CORALSON/Yohanna_Coralson.dfm'),
            DFMModelInfo(name='Zahar Lupin', model_path=models_path / f'Zahar_Lupin.dfm', url=rf'https://github.com/iperov/DeepFaceLive/releases/download/ZAHAR_LUPIN/Zahar_Lupin.dfm'),
        ]

    # Check both layouts for local copies of the listed downloads.
    local = dfm_files(models_path)
    for i, info in enumerate(dfm_models):
        path = local.pop(info.get_model_path(), None)
        if path is not None:
            dfm_models[i] = DFMModelInfo(info.get_name(), path, info.get_url())
    dfm_models.extend(DFMModelInfo(path.stem, path) for path in sorted(local.values()))

    return dfm_models

def get_available_devices() -> List[Device]:
    """
    """
    return get_available_devices_info()


class DFMModel:
    def __init__(self, model_path : Path, device : Device = None):
        if device is None:
            device = lib_ort.get_cpu_device_info() if lib_ort.is_available() else DeviceSpec('torch', 'cpu')
        self._model_path = model_path

        self._sess = create_session(model_path, device)
        inputs = self._sess.get_inputs()
        if (len(inputs) not in (1, 2) or 'in_face' not in inputs[0].name
                or (len(inputs) == 2 and 'morph_value' not in inputs[1].name)):
            raise ValueError('Expected a DFM face input and an optional morph value')
        self._input_height, self._input_width = inputs[0].shape[1:3]
        self._face_input = inputs[0].name
        self._morph_input = inputs[1].name if len(inputs) == 2 else None

    def get_model_path(self) -> Path: return self._model_path
    def get_input_res(self) -> Tuple[int, int]:
        return self._input_width, self._input_height

    def has_morph_value(self) -> bool:
        return self._morph_input is not None

    def can_use_tensorrt(self):
        return getattr(self._sess, 'supports_tensorrt', False)

    def has_tensorrt_plan(self):
        return self.can_use_tensorrt() and self._sess.has_tensorrt_plan(self._model_path)

    def enable_tensorrt(self, cancel=None, *, cache_only=False, rebuild=False, progress=None):
        """Switch this model only after TensorRT matches its native Torch outputs."""
        if not self.can_use_tensorrt():
            raise ValueError('TensorRT requires a DFM on an NVIDIA Torch device')
        self._sess.enable_tensorrt(self._model_path, cancel, cache_only=cache_only, rebuild=rebuild, progress=progress)

    def restore_pytorch(self, device):
        """Reload the original weights before releasing the working engine."""
        session = create_session(self._model_path, device)
        if session.dfm_digest != self._sess.dfm_digest:
            raise ValueError('The original DFM changed while TensorRT was active')
        self._sess = session

    def convert(self, img, morph_factor=0.75, *, two_pass=False, on_device=None):
        """Return NHWC face, celebrity mask and source mask at the input size and dtype."""
        ip = ImageProcessor(img)
        batch, height, width, channels = ip.get_dims()
        dtype = ip.get_dtype()

        def prepare(image):
            return image.resize(self.get_input_res()).ch(3).to_ufloat32().get_image('NHWC')

        def restore(array, channels):
            return ImageProcessor(array).resize((width, height)).ch(channels).to_dtype(dtype).get_image('NHWC')

        # Keep OpenCV's byte resize. A CUDA session can normalize the first
        # three-channel crop after upload, before running the same FP32 network.
        if (dtype == np.uint8 and batch == 1 and channels == 3 and img.flags.c_contiguous
                and getattr(self._sess, 'dfm_byte_input', False)):
            face_input = ip.resize(self.get_input_res()).get_image('NHWC')
        else:
            face_input = prepare(ip)
        feed = {self._face_input: face_input}
        if self.has_morph_value():
            feed[self._morph_input] = np.float32([morph_factor])

        def prepare_second(first):
            return prepare(ImageProcessor(restore(first, 3)))

        if hasattr(self._sess, 'run_dfm'):
            source, face, celeb = self._sess.run_dfm(feed, (height, width), dtype,
                                                     prepare_second if two_pass else None,
                                                     on_device=on_device)
        else:
            source, face, celeb = self._sess.run(None, feed)
            if two_pass:
                feed[self._face_input] = prepare_second(face)
                _, face, celeb = self._sess.run(None, feed)
        return restore(face, 3), restore(celeb, 1), restore(source, 1)


class DFMModelInitializer:
    """
    class to initialize DFMModel from DFMModelInfo

    use .process_events() to iterate initialization process with events
    """

    class Events:
        prev_status_initializing : bool = False
        prev_status_downloading  : bool = False
        prev_status_initialized  : bool = False
        prev_status_error        : bool = False

        new_status_initializing : bool = False
        new_status_downloading  : bool = False
        new_status_initialized  : bool = False
        new_status_error        : bool = False

        download_progress : float = None
        error : str = None
        dfm_model : DFMModel = None

    def __init__(self, dfm_model_info : DFMModelInfo, device : Device = None ): self._gen = self._generator(dfm_model_info, device)
    def process_events(self) -> 'DFMModelInitializer.Events': return next(self._gen)
    def _generator(self, dfm_model_info : DFMModelInfo, device : Device = None) -> Iterator['DFMModelInitializer.Events']:
        """
        Creates a generator object to initialize DFM model from provided parameters

        """

        INITIALIZING, DOWNLOADING, INITIALIZED, ERROR, = range(4)
        downloader : ThreadFileDownloader = None
        url = dfm_model_info.get_url()
        status = None
        while True:
            events = DFMModelInitializer.Events()

            new_status = status

            if status is None:
                new_status = INITIALIZING

            elif status == INITIALIZING:
                model_path = dfm_model_info.get_model_path()

                if not model_path.exists():
                    
                    if url is None:
                        new_status = ERROR
                        events.error = 'Model file is not found and URL is not defined.'
                    else:
                        downloader = ThreadFileDownloader(url=url, savepath=model_path)
                        new_status = DOWNLOADING
                else:
                    error = None
                    try:
                        dfm_model = DFMModel(model_path, device)
                    except Exception as e:
                        error = str(e)

                    if error is None:
                        new_status = INITIALIZED
                        events.dfm_model = dfm_model
                    else:
                        new_status = ERROR
                        events.error = error

            elif status == DOWNLOADING:
                error = downloader.get_error()
                if error is None:
                    progress = downloader.get_progress()
                    if progress == 100.0:
                        new_status = INITIALIZING
                    else:
                        events.download_progress = progress
                else:
                    new_status = ERROR
                    events.error = f'Unable to download {url}, error:' + error

            if new_status != status:
                events.prev_status_initializing = status == INITIALIZING
                events.prev_status_downloading  = status == DOWNLOADING
                events.prev_status_initialized  = status == INITIALIZED
                events.prev_status_error        = status == ERROR

                events.new_status_initializing = new_status == INITIALIZING
                events.new_status_downloading  = new_status == DOWNLOADING
                events.new_status_initialized  = new_status == INITIALIZED
                events.new_status_error        = new_status == ERROR
                status = new_status

            yield events

def DFMModel_from_path(model_path : Path, device : Device = None) -> DFMModel:
    """
    instantiates DFMModel
    """
    return DFMModel(model_path=model_path, device=device)

def DFMModel_from_info(dfm_model_info : DFMModelInfo, device : Device = None) -> DFMModelInitializer:
    """
    instantiates DFMModelInitializer
    """
    return DFMModelInitializer(dfm_model_info=dfm_model_info, device=device)
