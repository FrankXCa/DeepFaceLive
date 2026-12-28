"""Exercise the desktop application without using the camera.

S1-S5 check imports, OpenCL, ORT execution, weights and model inference.
S6 drives the worker graph through the same control sheets as the UI.
S7 starts the Qt application in a separate process.

Use --torch-preload for strict CUDA execution probes, including a spawned
worker. Use --torch-pipeline cpu or cuda to exercise S6 on repository videos
using --route dfm, insight or animator. Keep reports and user data local.
"""

import argparse
import importlib
import json
import multiprocessing as mp
import os
import re
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modelhub.assets import MODEL_FILES


@dataclass
class StageResult:
    key: str
    name: str
    status: str = 'PENDING'   # PASS | SKIPPED | FAIL
    detail: str = ''
    data: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# S1 imports
# ---------------------------------------------------------------------------

APP_MODULES = [
    'apps.DeepFaceLive.DeepFaceLiveApp',
    'apps.DeepFaceLive.backend',
    'apps.DeepFaceLive.backend.BackendBase',
    'apps.DeepFaceLive.backend.FileSource',
    'apps.DeepFaceLive.backend.CameraSource',
    'apps.DeepFaceLive.backend.FaceDetector',
    'apps.DeepFaceLive.backend.FaceMarker',
    'apps.DeepFaceLive.backend.FaceAligner',
    'apps.DeepFaceLive.backend.FaceAnimator',
    'apps.DeepFaceLive.backend.FaceSwapInsight',
    'apps.DeepFaceLive.backend.FaceSwapDFM',
    'apps.DeepFaceLive.backend.FrameAdjuster',
    'apps.DeepFaceLive.backend.FaceMerger',
    'apps.DeepFaceLive.backend.StreamOutput',
]
XLIB_MODULES = [
    'xlib.avecl',
    'xlib.avecl._internal.backend.OpenCL',
    'xlib.onnxruntime',
    'xlib.file',
    'xlib.mp',
    'xlib.mp.csw',
    'xlib.qt',
    'xlib.qt.core.widget',
    'xlib.qt.widgets.QXFixedLayeredImages',
    'xlib.face',
    'xlib.cv',
    'xlib.os',
    'modelhub',
    'modelhub.DFLive',
    'modelhub.onnx',      # re-exports all 7 ONNX model classes in its __init__
    'modelhub.cv',
    # NOTE: modelhub.torch.* is excluded — trainer-only path that imports torch,
    # if Torch is unavailable.
]
UI_MODULES = [
    'apps.DeepFaceLive.ui.QFaceDetector',
    'apps.DeepFaceLive.ui.QFaceMarker',
    'apps.DeepFaceLive.ui.QFaceAligner',
    'apps.DeepFaceLive.ui.QFaceAnimator',
    'apps.DeepFaceLive.ui.QFaceSwapInsight',
    'apps.DeepFaceLive.ui.QFaceSwapDFM',
    'apps.DeepFaceLive.ui.QFrameAdjuster',
    'apps.DeepFaceLive.ui.QFaceMerger',
    'apps.DeepFaceLive.ui.QFileSource',
    'apps.DeepFaceLive.ui.QCameraSource',
    'apps.DeepFaceLive.ui.QStreamOutput',
    'apps.DeepFaceLive.ui.widgets.QCSWControl',
    'apps.DeepFaceLive.ui.widgets.QSliderCSWNumber',
]


def stage_S1_imports() -> StageResult:
    r = StageResult('S1', 'imports')
    failed = []
    for name in XLIB_MODULES + APP_MODULES + UI_MODULES:
        try:
            importlib.import_module(name)
        except Exception as e:  # noqa: BLE001
            failed.append(f'{name}: {e!r}')
    if failed:
        r.status, r.detail = 'FAIL', '; '.join(failed)
        r.data['failed'] = failed
    else:
        n = len(XLIB_MODULES + APP_MODULES + UI_MODULES)
        r.status, r.detail = 'PASS', f'{n} modules imported cleanly'
    return r


# ---------------------------------------------------------------------------
# S2/S3 device discovery
# ---------------------------------------------------------------------------

def stage_S2_avecl() -> StageResult:
    r = StageResult('S2', 'avecl_opencl_devices')
    try:
        from xlib.avecl import get_available_devices_info
        infos = get_available_devices_info()
        r.data['devices'] = [str(d) for d in infos]
        if infos:
            r.status, r.detail = 'PASS', f'{len(infos)} OpenCL device(s) visible'
        else:
            r.status = 'SKIPPED'
            r.detail = 'no OpenCL ICD / devices visible (avecl GPU paths fall back to CPU)'
    except Exception as e:  # noqa: BLE001
        r.status = 'SKIPPED'
        r.detail = f'avecl device discovery unavailable: {e!r}'
    return r


# ---------------------------------------------------------------------------
# S3 ORT diagnostics: enumeration vs actual session creation
# ---------------------------------------------------------------------------

# Result of the torch preload performed in main() before any stage. In
# torch-preload mode S3 must be able to FAIL explicitly (not crash the
# driver) if the torch import itself failed.
_TORCH_PRELOAD_STATE: dict = {'imported': False, 'facts': None, 'error': None}

_ANSI_RE = re.compile(r'\x1b\[[0-9;]*[A-Za-z]')


def _make_probe_onnx() -> bytes:
    """Serialize a minimal ONNX model (16x16 float Add, opset 17) for EP
    session/inference probes. The node is named 'probe_add' so the
    node-assignment evidence can be matched against it. ir_version is pinned
    to 13 on purpose: onnx 1.23 writes IR 14 by default, which ORT 1.30.0
    rejects (max IR 13)."""
    import onnx
    from onnx import TensorProto, helper
    x = helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 16, 16])
    y = helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 16, 16])
    z = helper.make_tensor_value_info('z', TensorProto.FLOAT, [1, 16, 16])
    node = helper.make_node('Add', ['x', 'y'], ['z'], name='probe_add')
    graph = helper.make_graph([node], 'probe', [x, y], [z])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
    model.ir_version = 13
    onnx.checker.check_model(model)
    return model.SerializeToString()


@contextmanager
def _capture_native_log(enabled):
    """Capture native ORT diagnostics only inside the isolated probe worker."""
    if not enabled:
        yield lambda: ''
        return
    with tempfile.TemporaryFile() as capture, os.fdopen(os.dup(2), 'wb') as saved:
        def read():
            capture.seek(0)
            raw = capture.read()
            encoding = 'utf-16-le' if bytes([0]) in raw[:50] else 'utf-8'
            return _ANSI_RE.sub('', raw.decode(encoding, errors='replace')).strip()

        os.dup2(capture.fileno(), 2)
        try:
            yield read
        finally:
            os.dup2(saved.fileno(), 2)


def _short_error(text: str) -> Optional[str]:
    """Extract the canonical loader-failure sentence from ORT's fd-2 log,
    e.g.:
        Error loading "onnxruntime_providers_cuda.dll" which depends on
        "cublasLt64_13.dll" which is missing. (Error 126: "The specified
        module could not be found.")"""
    m = re.search(r'Error loading "[^"]*"(?: which depends on "[^"]*")?'
                  r' which is missing\.\s*\(Error 126: "[^"]*"\)', text)
    if m:
        return m.group(0)
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if 'Error 126' in line or 'Error loading' in line or 'Failed to load' in line:
            return line[:160]
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    return lines[0][:160] if lines else None


def _verify_node_execution(ep_name: str, assignment, log_text: str) -> tuple:
    """Prove the probe node executed on the requested EP. Evidence accepted
    (either is sufficient):
      (a) ORT's recorded per-node assignment: 'probe_add' is on `ep_name`
          and NO node is on any other EP; or
      (b) ORT's own init log line
          'All nodes placed on [<EP>]. Number of nodes: N' (requires the
          fd-2 capture of the isolated spawned probe).
    A CUDA EP appearing in sess.get_providers() is NOT accepted as evidence
    (ORT always registers the CPU EP as a fallback)."""
    if isinstance(assignment, dict):
        on_ep = assignment.get(ep_name) or []
        on_other = [n for ep, nodes in assignment.items()
                    if ep != ep_name for n in (nodes or [])]
        if 'probe_add' in on_ep and not on_other:
            return True, ('node-assignment API: probe_add on %s; no node on '
                          'any other EP (assignment=%r)' % (ep_name, assignment))
        if assignment:
            return False, ('node-assignment API: probe_add NOT on %s '
                           '(assignment=%r)' % (ep_name, assignment))
    m = re.search(r'All nodes placed on \[([^\]]+)\]\. Number of nodes: (\d+)',
                  log_text or '')
    if m:
        if m.group(1) == ep_name:
            return True, 'ORT init log: "All nodes placed on [%s]. Number of nodes: %s"' % (
                m.group(1), m.group(2))
        return False, ('ORT init log places all nodes on %s: "All nodes placed on '
                       '[%s]. Number of nodes: %s"' % (m.group(1), m.group(1), m.group(2)))
    return False, 'no node-assignment evidence available (API empty and log line absent)'


def _probe_ort_ep_session(providers: List[str], model_bytes: bytes,
                          capture_stderr: bool = False) -> dict:
    """Check provider activation and numerical output. For strict CUDA,
    verify the Add node's assignment and disable run-time fallback.
    """
    import numpy as np
    import onnxruntime as ort
    out: dict = {'providers_requested': providers}
    is_strict_cuda = (providers == ['CUDAExecutionProvider'])

    so = ort.SessionOptions()
    if 'CUDAExecutionProvider' in providers:
        # INFO+ logging: surfaces ORT's own 'All nodes placed on [...]'
        # line; graph-assignment recording: per-node EP evidence.
        so.log_severity_level = 0 if capture_stderr else 2
        so.add_session_config_entry('session.record_ep_graph_assignment_info', '1')

    with _capture_native_log(capture_stderr) as read_log:
        try:
            sess = ort.InferenceSession(model_bytes, so, providers=list(providers))
        except Exception as e:  # noqa: BLE001
            out.update({'session_created': False, 'session_error': repr(e),
                        'requested_ep_active': False, 'fallback_disabled': None,
                        'inference_ok': False, 'inference_allclose': False,
                        'inference_error': None, 'execution_verified': False,
                        'execution_evidence': 'session creation failed',
                        'node_assignment': None, 'ok': False})
            log_text = read_log()
            if log_text:
                out['stderr_log_tail'] = log_text[-2000:]
                out['exact_error'] = _short_error(log_text)
            return out

        out['session_created'] = True
        out['session_error'] = None
        active = sess.get_providers()
        out['active_providers'] = active
        out['requested_ep_active'] = providers[0] in active

        # Explicitly prevent run()-level EP fallback for the strict probe
        # (graph-time node fallback is proven via the assignment evidence).
        if is_strict_cuda:
            try:
                sess.disable_fallback()
                out['fallback_disabled'] = True
            except Exception as e:  # noqa: BLE001
                out['fallback_disabled'] = False
                out['fallback_error'] = repr(e)
        else:
            out['fallback_disabled'] = None

        # Node-assignment evidence (graph partition time).
        assignment = None
        try:
            subs = sess.get_provider_graph_assignment_info()
            assignment = {}
            for sg in subs:
                try:
                    nodes = [n.name for n in sg.get_nodes()]
                except Exception:  # noqa: BLE001
                    nodes = []
                assignment[sg.ep_name] = nodes
        except Exception as e:  # noqa: BLE001
            out['assignment_error'] = repr(e)
        out['node_assignment'] = assignment

        a = np.random.default_rng(0).random((1, 16, 16), dtype=np.float32)
        b = np.random.default_rng(1).random((1, 16, 16), dtype=np.float32)
        t0 = time.perf_counter()
        try:
            z = sess.run(None, {'x': a, 'y': b})
            dt = (time.perf_counter() - t0) * 1000
            out['inference_ok'] = True
            out['inference_allclose'] = bool(np.allclose(z[0], a + b))
            out['inference_error'] = None
            out['ms'] = round(dt, 1)
        except Exception as e:  # noqa: BLE001
            out['inference_ok'] = False
            out['inference_allclose'] = False
            out['inference_error'] = repr(e)
            out['execution_verified'] = False
            out['execution_evidence'] = 'inference failed'
            out['ok'] = False
            log_text = read_log()
            if log_text:
                out['stderr_log_tail'] = log_text[-2000:]
                out['exact_error'] = _short_error(log_text)
            return out

        # Execution verification: for the strict CUDA probe the probe node
        # must be PROVEN to execute on CUDA; for a single-EP session the
        # active requested EP is the proof (no fallback EP exists to take
        # the node); the reference ['CUDA','CPU'] probe allows node-level
        # fallback (informational only).
        if is_strict_cuda:
            out['execution_verified'], out['execution_evidence'] = \
                _verify_node_execution('CUDAExecutionProvider',
                                       assignment, read_log())
        elif len(providers) == 1:
            out['execution_verified'] = out['requested_ep_active']
            out['execution_evidence'] = ('single-EP session: no fallback EP can '
                                         'receive nodes'
                                         if out['requested_ep_active']
                                         else 'requested EP not active')
        else:
            out['execution_verified'] = None
            out['execution_evidence'] = ('reference session: node-level fallback '
                                         'allowed (assignment recorded)')

        ok = (out['requested_ep_active'] and out['inference_ok']
                     and out['inference_allclose'] and out['execution_verified'])
        if is_strict_cuda:
            # Fail closed: a strict probe that cannot prove run()-level
            # fallback disabling is not 'ok' (disable_fallback() raising or
            # being unavailable defeats the strict guarantee).
            ok = ok and out.get('fallback_disabled') is True
        out['ok'] = bool(ok)
        log_text = read_log()
        if log_text:
            out['stderr_log_tail'] = log_text[-2000:]
            out['exact_error'] = _short_error(log_text)
        return out


def _gpu_driver_version() -> dict:
    """Best-effort GPU driver version, backend-agnostic. Returns
    {'driver_version': str|None, 'source': str, 'note': str|None} — the note
    states explicitly WHY it is unavailable on other backends (no NVIDIA
    driver => not applicable, not an error). NVML is used via ctypes
    (no pip dependency); it is present on any machine with an NVIDIA
    driver regardless of torch."""
    try:
        import ctypes
        try:
            nvml = ctypes.CDLL('nvml.dll')
        except OSError:
            nvml = None
        if nvml is not None:
            init = getattr(nvml, 'nvmlInit_v2', None) or getattr(nvml, 'nvmlInit', None)
            if init is not None and init() == 0:
                try:
                    buf = ctypes.create_string_buffer(80)
                    if nvml.nvmlSystemGetDriverVersion(buf, 80) == 0:
                        v = buf.value.decode('ascii', 'replace').strip()
                        if v:
                            return {'driver_version': v, 'source': 'nvml'}
                    return {'driver_version': None, 'source': 'nvml',
                            'note': 'NVML initialized but driver version query failed'}
                finally:
                    try:
                        nvml.nvmlShutdown()
                    except Exception:  # noqa: BLE001
                        pass
            return {'driver_version': None, 'source': 'nvml',
                    'note': 'NVML init failed (NVIDIA driver present but NVML unusable)'}
    except Exception:  # noqa: BLE001
        pass
    return {'driver_version': None, 'source': 'unavailable',
            'note': ('no NVIDIA driver detected (nvml.dll absent); driver version '
                     'not applicable for non-NVIDIA GPU backends (AMD/Intel: query '
                     'with the vendor tooling)')}


# ---------------------------------------------------------------------------
# S3 spawned worker-shaped coexistence probe (multiprocessing 'spawn')
# ---------------------------------------------------------------------------

def _worker_coexistence_probe(torch_preload: bool) -> dict:
    """Runs INSIDE the spawned probe process (worker shape — a fresh
    interpreter, exactly like the Phase-1 BackendWorker processes). In
    torch-preload mode Torch is imported and its CUDA context initialized
    BEFORE any ORT activity. This process owns the fd-2 capture (isolated:
    worst case only the short-lived probe child is affected, and it exits
    immediately after posting its result)."""
    res: dict = {'child_pid': os.getpid(), 'torch_preload': torch_preload}
    if torch_preload:
        try:
            import torch
            torch.cuda.is_available()
            avail = bool(torch.cuda.is_available())
            res['torch'] = {
                'imported': True,
                'torch_version': torch.__version__,
                'torch_cuda_available': avail,
                'torch_cuda_runtime': (torch.version.cuda if avail else None),
                'torch_cudnn_version': (torch.backends.cudnn.version()
                                        if avail and torch.backends.cudnn.is_available()
                                        else None),
                'torch_gpu': (torch.cuda.get_device_name(0) if avail else None),
            }
        except BaseException as e:  # noqa: BLE001
            res['torch'] = {'imported': False, 'error': repr(e)}
            return res
    else:
        res['torch'] = {'imported': False,
                        'note': 'torch-less worker (standalone process shape)'}
    import onnxruntime as ort
    res['ort_version'] = ort.__version__
    res['providers'] = ort.get_available_providers()
    if 'CUDAExecutionProvider' not in res['providers']:
        res['cuda_ep_probe'] = {'attempted': False,
                                'reason': 'CUDA EP not enumerated'}
        return res
    res['cuda_ep_probe'] = _probe_ort_ep_session(['CUDAExecutionProvider'],
                                                 _make_probe_onnx(),
                                                 capture_stderr=True)
    return res


def _worker_probe_target(sender, torch_preload: bool) -> None:
    with sender:
        try:
            result = _worker_coexistence_probe(torch_preload)
        except Exception as exc:
            result = {'fatal_error': repr(exc)}
        sender.send(result)


def _run_worker_probe(torch_preload: bool, timeout_s: float = 180.0) -> dict:
    """Use the application's spawn model. The one-way pipe supports a timed read."""
    ctx = mp.get_context('spawn')
    receiver, sender = ctx.Pipe(duplex=False)
    worker = ctx.Process(target=_worker_probe_target, args=(sender, torch_preload))
    start = time.perf_counter()
    result = dict(completed=False, timeout=None)
    with receiver:
        worker.start()
        sender.close()
        try:
            if receiver.poll(timeout_s):
                result.update(receiver.recv())
                result['completed'] = 'fatal_error' not in result
            else:
                result['timeout'] = 'No response from the provider probe'
        except (EOFError, OSError) as exc:
            result['read_error'] = repr(exc)
        finally:
            worker.join(0 if result['timeout'] else 30)
            if worker.is_alive():
                worker.terminate()
                worker.join(10)
                result['timeout'] = result['timeout'] or 'Provider probe did not exit'
    result.update(child_exitcode=worker.exitcode, ms=round((time.perf_counter() - start) * 1000, 1))
    return result


def _worker_probe_problems(worker: dict) -> List[str]:
    error = worker.get('timeout') or worker.get('fatal_error') or worker.get('read_error')
    if error:
        return [f'worker_coexistence_probe: {error}']
    if not worker.get('completed') or worker.get('child_exitcode') != 0:
        return ['worker_coexistence_probe: worker did not finish normally']
    return []


def _strict_probe_problems(label: str, probe: dict) -> List[str]:
    """Finding-gate for a strict CUDA EP probe: ALL of these must hold:
    session created; run()-level EP fallback disabled; requested EP active
    in the created session (provider-factory fallback check); inference ok
    + allclose; node execution on the requested EP verified."""
    if not isinstance(probe, dict) or probe.get('attempted') is False:
        return [f'{label}: not attempted ({probe.get("reason") if isinstance(probe, dict) else "missing"})']
    if probe.get('session_created') is not True:
        return [f"{label}: session creation failed: {probe.get('session_error')}"]
    problems = []
    if probe.get('fallback_disabled') is not True:
        problems.append(f"{label}: run()-level EP fallback not disabled "
                        f"(fallback_disabled={probe.get('fallback_disabled')}"
                        + (f", {probe.get('fallback_error')}"
                           if probe.get('fallback_error') else ''))
    if not probe.get('requested_ep_active'):
        problems.append(f"{label}: requested EP not active in created session "
                        f"(silent CPU fallback) — active={probe.get('active_providers')}")
    if not probe.get('inference_ok') or not probe.get('inference_allclose'):
        problems.append(f"{label}: inference failed/mismatch: "
                        f"{probe.get('inference_error') or 'output mismatch'}")
    if probe.get('execution_verified') is not True:
        problems.append(f"{label}: node execution not verified on CUDA "
                        f"({probe.get('execution_evidence')})")
    return problems


def stage_S3_ort(torch_preload: bool = False) -> StageResult:
    r = StageResult('S3', 'onnxruntime_diagnostics')
    try:
        import importlib.util
        import onnxruntime as ort
        from xlib.onnxruntime import device as ort_dev
        providers = ort.get_available_providers()   # (1) ENUMERATION
        r.data['available_providers'] = providers
        devs = ort_dev.get_available_devices_info(include_cpu=True)
        r.data['devices'] = [str(d) for d in devs]
        cuda_enumerated = 'CUDAExecutionProvider' in providers

        # (2) runtime version block. In torch-preload mode main() has
        # already imported torch and initialized its CUDA context *before
        # any ORT activity in this process* (the Feature-2 coexistence
        # precondition); the facts come from that preload state so a failed
        # torch import is reported, not fatal.
        runtime = {'python': sys.version.split()[0],
                   'ort_version': ort.__version__,
                   'torch_preload_requested': torch_preload}
        if torch_preload:
            st = _TORCH_PRELOAD_STATE
            if st['imported']:
                runtime['torch'] = {'imported': True, **st['facts']}
            else:
                runtime['torch'] = {'imported': False, 'error': st['error']}
        else:
            spec = importlib.util.find_spec('torch')
            runtime['torch'] = (
                {'imported': False, 'installed': False,
                 'note': 'torch not installed in this environment'}
                if spec is None else
                {'imported': False, 'installed': True,
                 'note': 'torch installed but not imported (torch-less process)'})
        runtime['driver'] = _gpu_driver_version()
        r.data['runtime'] = runtime

        # Execution in the driver and the spawned process is checked independently.
        model = _make_probe_onnx()
        r.data['cpu_ep_session'] = _probe_ort_ep_session(['CPUExecutionProvider'], model)
        if cuda_enumerated:
            r.data['cuda_ep_session_strict'] = _probe_ort_ep_session(
                ['CUDAExecutionProvider'], model)
            r.data['cuda_ep_session_reference'] = _probe_ort_ep_session(
                ['CUDAExecutionProvider', 'CPUExecutionProvider'], model)
        else:
            r.data['cuda_ep_session_strict'] = {'attempted': False,
                                                'reason': 'CUDA EP not enumerated'}
            r.data['cuda_ep_session_reference'] = {'attempted': False,
                                                   'reason': 'CUDA EP not enumerated'}

        r.data['worker_coexistence_probe'] = _run_worker_probe(torch_preload)

        if torch_preload:
            r.data['cuda_ep_expected'] = 'OK'
        else:
            r.data['cuda_ep_expected'] = ('FAIL (expected, deferred): standalone '
                                          'process has no nvidia runtime deps '
                                          'preloaded — the Phase-0 standalone '
                                          'limitation, not a regression')

        # (5) stage gate.
        failed = []
        cpu = r.data['cpu_ep_session']
        if not cpu.get('ok'):
            failed.append(f"cpu_ep_session: {cpu.get('session_error') or cpu.get('inference_error') or 'EP not active / inference mismatch'}")

        worker = r.data['worker_coexistence_probe']
        # Transport-level acceptance (BOTH modes): result received,
        # completed, no timeout, no fatal/reader error, child_exitcode == 0.
        # A child that published a valid-looking result but then exited
        # nonzero is a failure (abnormal exit).
        worker_problems = _worker_probe_problems(worker)
        failed.extend(worker_problems)
        worker_ok = not worker_problems
        if torch_preload:
            # ALL of these must hold; any violation fails S3 (regression).
            tf = runtime['torch']
            if not (isinstance(tf, dict) and tf.get('imported')):
                failed.append(f"torch import failed in driver process: {tf.get('error') or 'unknown'}")
            elif not tf.get('torch_cuda_available'):
                failed.append('torch.cuda.is_available() is not True (driver process)')
            if not cuda_enumerated:
                failed.append('CUDA EP not enumerated (must never be treated as not-attempted in torch-preload mode)')
            failed.extend(_strict_probe_problems('driver cuda_ep_session_strict',
                                                 r.data['cuda_ep_session_strict']))
            if worker_ok:
                wtorch = worker.get('torch', {})
                if not wtorch.get('imported'):
                    failed.append(f"worker torch import failed: {wtorch.get('error') or 'unknown'}")
                elif not wtorch.get('torch_cuda_available'):
                    failed.append('worker torch.cuda.is_available() is not True')
                elif 'CUDAExecutionProvider' not in worker.get('providers', []):
                    failed.append('worker: CUDA EP not enumerated')
                else:
                    failed.extend(_strict_probe_problems('worker cuda_ep_probe',
                                                         worker.get('cuda_ep_probe')))
        # torch-less run: strict CUDA EP failures are the recorded DEFERRED
        # state (data, not a stage failure) — transport-level worker
        # problems (crash / timeout / abnormal exit) already fail S3 above.

        if failed:
            r.status = 'FAIL'
            r.detail = f"providers={providers}; " + '; '.join(failed[:6])
        else:
            r.status = 'PASS'
            strict = r.data['cuda_ep_session_strict']
            if cuda_enumerated:
                if strict.get('ok') and strict.get('execution_verified'):
                    cuda_txt = (f"cuda_ep_session_strict=OK "
                                f"(node execution verified: "
                                f"{strict.get('execution_evidence', '')[:80]})")
                else:
                    exact = (strict.get('exact_error')
                             or (worker.get('cuda_ep_probe') or {}).get('exact_error')
                             or strict.get('session_error') or 'n/a')
                    if torch_preload:
                        cuda_txt = f'cuda_ep_session_strict=FAIL (regression): {exact}'
                    else:
                        cuda_txt = (f'cuda_ep_session_strict=FAIL(deferred, expected: '
                                    f'standalone-process limitation) exact: {exact}')
            else:
                cuda_txt = ('cuda_ep_session_strict=not enumerated'
                            if torch_preload
                            else 'cuda_ep_session_strict=not enumerated (recorded)')
            wprobe = worker.get('cuda_ep_probe') if worker.get('completed') else None
            if isinstance(wprobe, dict) and wprobe.get('ok'):
                worker_txt = 'worker_coexistence_probe=OK'
            elif torch_preload:
                worker_txt = 'worker_coexistence_probe=FAIL (see data)'
            else:
                worker_txt = 'worker_coexistence_probe=FAIL(deferred, expected in torch-less mode)'
            r.detail = (f"providers={providers}; {len(devs)} device(s) registered; "
                        f"cpu_ep_session={cpu.get('ms')}ms; {cuda_txt}; {worker_txt}; "
                        f"driver={runtime['driver'].get('driver_version') or 'n/a (' + runtime['driver'].get('source', '') + ')'}")
    except Exception as e:  # noqa: BLE001
        r.status, r.detail = 'FAIL', f'{e!r}\n{traceback.format_exc()}'
    return r

# ---------------------------------------------------------------------------
# S4 model assets
# ---------------------------------------------------------------------------

# Authoritative split layout for the six repository-owned split assets:
# the expected part index set for each asset is 0..N-1, exactly as these
# assets are tracked in this repository (see PHASE1_STATE.md §5.3).
# Deliberately narrow: user `.dfm` models and future unknown assets have NO
# authoritative expectation and are never assumed to be split.
REPO_SPLIT_LAYOUT = {
    'S3FD.onnx': 2,            # modelhub/onnx/S3FD/S3FD.onnx (detector_s3fd_onnx)
    'lbfmodel.yaml': 2,        # modelhub/cv/FaceMarkerLBF/lbfmodel.yaml (marker_lbf_yaml)
    'generator.onnx': 4,       # modelhub/onnx/LIA/generator.onnx (aligner_lia_generator)
    'inswapper_128.onnx': 12,  # modelhub/onnx/InsightFaceSwap/ (swapper_inswapper)
    'w600k_r50.onnx': 4,       # modelhub/onnx/InsightFaceSwap/w600k_r50.onnx (swapper_w600k)
    'S3FD.pth': 2,             # modelhub/torch/S3FD/S3FD.pth (trainer_s3fd_pth)
}


def _sha256_file(p: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _split_parts_for(p: Path) -> tuple:
    """Enumerate the split parts of the asset at `p` — `<filename>.part<N>`
    files in the same directory — INDEPENDENTLY of whether the merged file
    also exists (tracked split parts must be visible in the manifest even
    when a merged file shadows them). Every part is hashed; numeric part
    continuity is verified (0..N-1) and any deviation is reported
    explicitly ('gap') rather than assumed away. Returns (parts, state)
    with state in {'none', 'continuity-ok', 'gap'}; completeness against
    the merged file (when it exists) is verified separately by
    _verify_split_reconstruction()."""
    prefix = p.name + '.part'
    out = []
    try:
        names = os.listdir(str(p.parent))
    except OSError:
        return out, 'none'
    for name in names:
        if not name.startswith(prefix):
            continue
        tail = name[len(prefix):]
        if not tail.isdigit():
            continue
        q = p.parent / name
        try:
            size = q.stat().st_size
        except OSError:
            continue
        out.append({'file': name, 'part': int(tail),
                    'size_bytes': size,
                    'size_mb': round(size / 1024 ** 2, 1),
                    'sha256': _sha256_file(q)})
    out.sort(key=lambda d: d['part'])
    if not out:
        return out, 'none'
    nums = [d['part'] for d in out]
    if nums == list(range(len(nums))):
        return out, 'continuity-ok'
    return out, 'gap'


def _authoritative_part_check(p: Path, parts: list) -> dict:
    """Validate the discovered split parts of `p` against the
    AUTHORITATIVE expected index set 0..N-1 from REPO_SPLIT_LAYOUT (the
    repository's known tracked split-asset layout) — never against
    len(discovered_parts). Detects: zero discovered parts where parts are
    expected, missing first / internal / terminal parts, unexpected extra
    parts, and duplicate / ambiguous part indices (e.g. `part1` and
    `part01` both parsing to index 1). Part-set completeness is judged
    independently of the merged file's presence. Assets without an
    authoritative layout (user `.dfm` models, future unknown assets) return
    {'authoritative': False} and keep the legacy continuity-only
    semantics — no expected counts are invented for them."""
    n = REPO_SPLIT_LAYOUT.get(p.name)
    if n is None:
        return {'authoritative': False}
    expected = set(range(n))
    by_index = {}
    for d in parts:
        by_index.setdefault(d['part'], []).append(d['file'])
    discovered = set(by_index)
    missing = sorted(expected - discovered)
    extra = sorted(discovered - expected)
    dups = [{'index': i, 'files': sorted(by_index[i])}
            for i in sorted(by_index) if len(by_index[i]) > 1]
    return {'authoritative': True,
            'expected_parts': n,
            'expected_index_set': '0..%d' % (n - 1),
            'parts_found': len(discovered),
            'discovered_index_set': sorted(discovered),
            'missing_parts': missing,
            'extra_parts': extra,
            'duplicate_parts': dups,
            'zero_parts': not discovered,
            'complete': (not missing) and (not extra) and (not dups)}


def _verify_split_reconstruction(p: Path, parts: list, merged_size: int,
                                 merged_sha256: str) -> dict:
    """Verify that the ordered split parts RECONSTRUCT the merged file:
    stream-concatenate the parts in part order (0..N-1; continuity checked
    by the caller) and compare the reconstructed total size and SHA-256
    against the merged file. A truncated terminal part set (or any
    corrupted part) can NEVER verify — its concatenation differs in size
    and/or hash from the merged file. Returns a machine-readable result
    dict (verification method + every check)."""
    import hashlib
    h = hashlib.sha256()
    total = 0
    for d in parts:
        with open(p.parent / d['file'], 'rb') as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
                h.update(chunk)
        total += d['size_bytes']
    size_match = total == merged_size
    digest = h.hexdigest()
    hash_match = digest == merged_sha256
    return {'method': 'streaming-concatenation of ordered parts vs merged file (total size + SHA-256)',
            'parts_ordered': [d['part'] for d in parts],
            'reconstructed_size_bytes': total,
            'merged_size_bytes': merged_size,
            'size_match': size_match,
            'reconstructed_sha256': digest,
            'merged_sha256': merged_sha256,
            'hash_match': hash_match,
            'verified': bool(size_match and hash_match)}


def stage_S4_assets(userdata: Path) -> StageResult:
    r = StageResult('S4', 'model_assets')
    inv = {}
    for name, p in MODEL_FILES:
        p = Path(p)
        full = p.exists()
        parts, cont_state = _split_parts_for(p)
        if full:
            entry = {'status': 'full+parts' if parts else 'full',
                     'size_bytes': p.stat().st_size,
                     'size_mb': round(p.stat().st_size / 1024 ** 2, 1),
                     'sha256': _sha256_file(p)}
        elif parts:
            entry = {'status': 'parts',
                     'size_mb': round(sum(d['size_mb'] for d in parts), 1),
                     'merge_command': 'python main.py dev merge_large_files'}
        else:
            entry = {'status': 'missing'}
        auth = _authoritative_part_check(p, parts)
        if parts:
            entry['parts'] = parts
            entry.setdefault('merge_command', 'python main.py dev merge_large_files')
        if auth.get('authoritative'):
            # Repository-owned split asset: completeness is judged against
            # the AUTHORITATIVE expected index set 0..N-1
            # (REPO_SPLIT_LAYOUT), never against len(discovered parts).
            # Any expected-part mismatch (zero discovered parts, missing
            # first / internal / terminal part, unexpected extra part,
            # duplicate / ambiguous part index) is incomplete and fails S4
            # — even when the merged file is absent.
            entry['parts_expectation'] = auth
            if not auth['complete']:
                reasons = []
                if auth['zero_parts']:
                    reasons.append('zero discovered parts '
                                   "(expected %d)" % auth['expected_parts'])
                if auth['missing_parts']:
                    reasons.append('missing part index '
                                   f"{auth['missing_parts']}")
                if auth['extra_parts']:
                    reasons.append('unexpected extra part index '
                                   f"{auth['extra_parts']}")
                for d in auth['duplicate_parts']:
                    reasons.append("duplicate/ambiguous part index "
                                   f"{d['index']} (files {d['files']})")
                if cont_state == 'gap':
                    reasons.append('part-index gap (continuity 0..N-1 violated)')
                entry['parts_state'] = 'incomplete'
                entry['parts_incomplete_reason'] = '; '.join(reasons)
            elif full:
                # Part set matches the authoritative layout: preserve the
                # streaming reconstruction / hash verification against the
                # merged file (total size + SHA-256).
                rec = _verify_split_reconstruction(
                    p, parts, entry['size_bytes'], entry['sha256'])
                entry['parts_verification'] = rec
                if rec['verified']:
                    entry['parts_state'] = 'complete'
                else:
                    entry['parts_state'] = 'incomplete'
                    entry['parts_incomplete_reason'] = (
                        'reconstruction mismatch vs merged file: '
                        + ('size ' if not rec['size_match'] else '')
                        + ('SHA-256 ' if not rec['hash_match'] else '')
                        + 'mismatch')
            else:
                # All expected parts present but the merged file is absent:
                # part-set completeness IS deterministically verified from
                # the authoritative expected index set; hash verification
                # is impossible — recorded distinctly, never certified as
                # hash-verified.
                entry['parts_state'] = 'parts_verified_no_merged'
                entry['parts_verification'] = {
                    'method': ('authoritative expected index set '
                               '(merged file missing — hash verification '
                               'impossible)'),
                    'part_set_verified': True,
                    'verified': False}
        else:
            # No authoritative layout (user .dfm / unknown future assets):
            # legacy semantics — parts are never assumed; continuity-only.
            if parts:
                if cont_state == 'gap':
                    entry['parts_state'] = 'incomplete'
                    entry['parts_incomplete_reason'] = 'part-index gap (continuity 0..N-1 violated)'
                elif full:
                    rec = _verify_split_reconstruction(
                        p, parts, entry['size_bytes'], entry['sha256'])
                    entry['parts_verification'] = rec
                    if rec['verified']:
                        entry['parts_state'] = 'complete'
                    else:
                        entry['parts_state'] = 'incomplete'
                        entry['parts_incomplete_reason'] = (
                            'reconstruction mismatch vs merged file: '
                            + ('size ' if not rec['size_match'] else '')
                            + ('SHA-256 ' if not rec['hash_match'] else '')
                            + 'mismatch')
                else:
                    # Merged file absent: reconstruction against it is
                    # impossible; continuity is the strongest available
                    # check and is recorded explicitly (NOT certified as
                    # verified).
                    entry['parts_state'] = 'unverified'
                    entry['parts_verification'] = {
                        'method': 'continuity only (merged file missing — reconstruction impossible)',
                        'verified': False}
        inv[name] = entry
    dfm_models = sorted((userdata / 'dfm_models').glob('*.dfm')) if userdata.exists() else []
    inv['dfm_user_models'] = [{'path': str(p), 'size_mb': round(p.stat().st_size / 1024 ** 2, 1),
                               'sha256': _sha256_file(p)} for p in dfm_models]
    r.data['inventory'] = inv
    r.data['parts_summary'] = {k: v['parts_state'] for k, v in inv.items()
                               if isinstance(v, dict) and v.get('parts_state')}
    incomplete = sorted(k for k, v in inv.items()
                        if isinstance(v, dict) and v.get('parts_state') == 'incomplete')
    fullish = [k for k, v in inv.items() if isinstance(v, dict) and v.get('status') in ('full', 'full+parts')]
    fp = [k for k, v in inv.items() if isinstance(v, dict) and v.get('status') == 'full+parts']
    po = [k for k, v in inv.items() if isinstance(v, dict) and v.get('status') == 'parts']
    ms = [k for k, v in inv.items() if isinstance(v, dict) and v.get('status') == 'missing']
    detail = (f"full(+parts): {fullish}; assets with split parts: {sorted(fp)}; "
              f"parts-only (merge before run): {po}; missing: {ms}; "
              f"parts incomplete (expected index set / size / SHA-256): {incomplete if incomplete else 'none'}; "
              f"dfm models: {len(dfm_models)}")
    if incomplete:
        reasons = {k: inv[k].get('parts_incomplete_reason', 'unknown') for k in incomplete}
        r.status = 'FAIL'
        r.detail = detail + ' — ' + '; '.join(f'{k}: {reasons[k]}' for k in incomplete)
    else:
        r.status = 'PASS'
        r.detail = detail
    return r
# ---------------------------------------------------------------------------
# S5 ORT session smoke
# ---------------------------------------------------------------------------

def stage_S5_ort_session() -> StageResult:
    r = StageResult('S5', 'ort_session_inference')
    onnx = REPO_ROOT / 'modelhub/onnx/YoloV5Face/YoloV5Face.onnx'
    if not onnx.exists():
        r.status, r.detail = 'SKIPPED', f'{onnx} not present'
        return r
    try:
        import numpy as np
        from xlib.onnxruntime import device as ort_dev
        from xlib.onnxruntime.InferenceSession import InferenceSession_with_device
        cpu_dev = ort_dev.get_cpu_device_info()
        sess = InferenceSession_with_device(str(onnx), cpu_dev)
        inp = sess.get_inputs()[0]
        name, shape = inp.name, inp.shape
        # [N, C, H, W] float32; handle symbolic dims
        n = 1
        c = shape[1] if isinstance(shape[1], int) else 3
        h = shape[2] if isinstance(shape[2], int) else 320
        w = shape[3] if isinstance(shape[3], int) else 320
        t0 = time.perf_counter()
        out = sess.run(None, {name: np.zeros((n, c, h, w), dtype=np.float32)})
        dt = (time.perf_counter() - t0) * 1000
        r.data = {'input': [name, [n, c, h, w]], 'outputs': [o.shape for o in out], 'ms': round(dt, 1)}
        r.status, r.detail = 'PASS', f'dummy inference in {dt:.1f} ms on {cpu_dev}'
    except Exception as e:  # noqa: BLE001
        r.status, r.detail = 'FAIL', f'{e!r}\n{traceback.format_exc()}'
    return r


# ---------------------------------------------------------------------------
# S6 full backend graph (mirrors QLiveSwap construction + frame pumping)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# S6 helpers: control-plane driving (what the UI panels do after user input)
# ---------------------------------------------------------------------------

def _probe_ort_device(dev) -> tuple:
    """Can an ORT session actually be created for this device in THIS
    environment? A driver-present GPU is *enumerated* even when the CUDA
    toolkit runtime DLLs (cublasLt/cudnn for the onnxruntime-gpu wheel) are
    absent, in which case session creation fails. Probing in this process is
    representative: workers inherit the same environment. Returns
    (usable, error_or_None)."""
    if dev is None or dev.is_cpu():
        return True, None
    try:
        from modelhub import onnx as onnx_models
        onnx_models.YoloV5Face(dev)
        return True, None
    except Exception as e:  # noqa: BLE001
        return False, repr(e)


def _pick_ort_device(choices, prefer_gpu: bool, probe_cache: dict):
    """first *usable* non-CPU ORT EP device if preferred, else the CPU
    device; per-EP usability is probed once (session creation) and cached"""
    from xlib.onnxruntime import ORTDeviceInfo
    choices = [d for d in choices if isinstance(d, ORTDeviceInfo)]
    if prefer_gpu:
        for d in choices:
            if d.is_cpu():
                continue
            key = f'{d.get_execution_provider()}[{d.get_index()}]'
            if key not in probe_cache:
                probe_cache[key] = _probe_ort_device(d)
            if probe_cache[key][0]:
                return d
    for d in choices:
        if d.is_cpu():
            return d
    return None


def _pick_avecl_device(choices):
    """prefer a NVIDIA OpenCL device, else the first GPU, else 'CPU'"""
    from xlib.avecl import DeviceInfo
    infos = [c for c in choices if isinstance(c, DeviceInfo)]
    for d in infos:
        if 'NVIDIA' in str(d):
            return d
    if infos:
        return infos[0]
    return 'CPU'


def _wait_started(host, timeout: float) -> bool:
    """pump one host until it reports STARTED (or it never starts)"""
    end = time.time() + timeout
    while time.time() < end:
        host.process_messages()
        if host.is_started():
            return True
        if host.is_stopped():
            break
        time.sleep(0.05)
    return host.is_started()


def _wait_settled(host, timeout: float) -> bool:
    """after a control-plane select the worker either restarts (process
    respawn -> host goes not-started) or continues in place; wait until the
    host reports STARTED again"""
    t = time.time()
    while time.time() - t < 5.0 and host.is_started():
        host.process_messages()
        time.sleep(0.02)
    return _wait_started(host, timeout)


def stage_S6_backend_graph(userdata: Path, out_dir: Path, no_cuda: bool,
                           n_frames: int, timeout: float, torch_pipeline=None, route=None) -> StageResult:
    r = StageResult('S6', 'backend_graph')
    route = route or ('dfm' if torch_pipeline else 'synthetic')
    animator = route == 'animator'
    real_faces = route != 'synthetic'
    r.data.update(userdata=str(userdata), route=route)
    source_dir = out_dir / 'inputs'
    for directory in (source_dir, userdata / 'dfm_models', userdata / 'output_sequence'):
        directory.mkdir(parents=True, exist_ok=True)
    import numpy as np
    if real_faces:
        from tools.parity.samples import samples
        clips = [frame for _, sample in samples() if 'video' in sample['manifest']
                 for frame in sample['frames'].values()]
        frames = [clips[i % len(clips)] for i in range(n_frames)]
        if route in ('insight', 'animator'):
            import cv2
            if not cv2.imwrite(str(source_dir / 'sample.png'), clips[-1]):
                raise ValueError('Cannot prepare the source sample')
    else:
        rng = np.random.default_rng(20240101)
        frames = [rng.integers(0, 255, size=(320, 320, 3), dtype=np.uint8) for _ in range(n_frames)]

    settings_dir = userdata / 'settings'
    settings_dir.mkdir(parents=True, exist_ok=True)

    if no_cuda:
        os.environ['NO_CUDA'] = '1'

    from xlib import appargs as lib_appargs
    # mirror main.py run argument setup (NO_CUDA apparg)
    lib_appargs.set_arg_bool('NO_CUDA', no_cuda)

    from apps.DeepFaceLive import backend

    t0 = time.time()
    # --- construction (identical to QLiveSwap.__init__) ---
    backend_db = backend.BackendDB(settings_dir / 'states.dat')
    weak_heap = backend.BackendWeakHeap(size_mb=2048)
    reemit = backend.BackendSignal()

    multi_sources_bc = backend.BackendConnection(multi_producer=True)
    det_bc = backend.BackendConnection()
    marker_bc = backend.BackendConnection()
    aligner_bc = backend.BackendConnection()
    swapper_bc = backend.BackendConnection()
    adjuster_bc = backend.BackendConnection()
    merger_bc = backend.BackendConnection()

    file_source = backend.FileSource(weak_heap=weak_heap, reemit_frame_signal=reemit,
                                     bc_out=multi_sources_bc, backend_db=backend_db)
    camera_source = backend.CameraSource(weak_heap=weak_heap, bc_out=multi_sources_bc, backend_db=backend_db)
    face_detector = backend.FaceDetector(weak_heap=weak_heap, reemit_frame_signal=reemit,
                                         bc_in=multi_sources_bc, bc_out=det_bc, backend_db=backend_db)
    face_marker = backend.FaceMarker(weak_heap=weak_heap, reemit_frame_signal=reemit,
                                     bc_in=det_bc, bc_out=marker_bc, backend_db=backend_db)
    face_aligner = backend.FaceAligner(weak_heap=weak_heap, reemit_frame_signal=reemit,
                                       bc_in=marker_bc, bc_out=aligner_bc, backend_db=backend_db)
    face_animator = backend.FaceAnimator(weak_heap=weak_heap, reemit_frame_signal=reemit,
                                         bc_in=aligner_bc, bc_out=merger_bc,
                                         animatables_path=source_dir, backend_db=backend_db)
    face_swap_insight = backend.FaceSwapInsight(weak_heap=weak_heap, reemit_frame_signal=reemit,
                                                bc_in=aligner_bc, bc_out=swapper_bc,
                                                faces_path=source_dir, backend_db=backend_db)
    face_swap_dfm = backend.FaceSwapDFM(weak_heap=weak_heap, reemit_frame_signal=reemit,
                                        bc_in=aligner_bc, bc_out=swapper_bc,
                                        dfm_models_path=userdata / 'dfm_models', backend_db=backend_db)
    frame_adjuster = backend.FrameAdjuster(weak_heap=weak_heap, reemit_frame_signal=reemit,
                                           bc_in=swapper_bc, bc_out=adjuster_bc, backend_db=backend_db)
    face_merger = backend.FaceMerger(weak_heap=weak_heap, reemit_frame_signal=reemit,
                                     bc_in=adjuster_bc, bc_out=merger_bc, backend_db=backend_db)
    stream_output = backend.StreamOutput(weak_heap=weak_heap, reemit_frame_signal=reemit,
                                         bc_in=merger_bc, save_default_path=userdata, backend_db=backend_db)

    all_backends = [file_source, camera_source, face_detector, face_marker, face_aligner,
                    face_animator, face_swap_insight, face_swap_dfm, frame_adjuster,
                    face_merger, stream_output]

    try:
        # Only one consumer can own the aligner ring. The animator sends its
        # result directly to the final ring, bypassing the merger.
        stage_bc = {'FaceDetector': det_bc, 'FaceMarker': marker_bc, 'FaceAligner': aligner_bc}
        expect_on = [file_source, face_detector, face_marker, face_aligner]
        if animator:
            expect_on.append(face_animator)
            stage_bc['FaceAnimator'] = merger_bc
        else:
            swapper = face_swap_insight if route == 'insight' else face_swap_dfm
            expect_on.extend((swapper, frame_adjuster, face_merger))
            stage_bc.update({type(swapper).__name__: swapper_bc,
                             'FrameAdjuster': adjuster_bc, 'FaceMerger': merger_bc})
        for host in expect_on:
            host.start()
        uid = 0
        frame_idx = 0
        deadline = time.time() + timeout
        push_done = False

        # Intermediate rings have a single consumer. Inspect their write
        # counters and read only the last ring, with StreamOutput disabled.
        merger_observed = 0
        face_records = []
        sent = {}
        received = []

        def pump(seconds=0.05):
            nonlocal uid, frame_idx, push_done, merger_observed
            end = time.time() + seconds
            while time.time() < end:
                for b in all_backends:
                    b.process_messages()
                # push one frame per pump step (rate-limited by the pump)
                if not push_done and frame_idx < len(frames):
                    if multi_sources_bc.is_full_read(1):
                        img = frames[frame_idx]
                        bcd = backend.BackendConnectionData(uid=uid)
                        bcd.assign_weak_heap(weak_heap)
                        bcd.set_is_frame_reemitted(False)
                        bcd.set_frame_count(0)
                        bcd.set_frame_num(uid)
                        bcd.set_frame_fps(10.0)
                        bcd.set_frame_timestamp(time.time())
                        name = f'smoke_{uid:04d}.png'
                        bcd.set_frame_image_name(name)
                        bcd.set_image(name, img)
                        sent[uid] = time.perf_counter()
                        multi_sources_bc.write(bcd)
                        uid += 1
                        frame_idx += 1
                        if frame_idx >= len(frames):
                            push_done = True
                # sole-consumer reads on the final ring (non-blocking)
                bcd = merger_bc.read(timeout=0)
                while bcd is not None:
                    received.append((bcd.get_uid(), time.perf_counter()))
                    merger_observed += 1
                    bcd.assign_weak_heap(weak_heap)
                    fsi_list = bcd.get_face_swap_info_list()
                    merged = bcd.get_image(bcd.get_merged_image_name())
                    swapped = next((bcd.get_image(f.face_swap_image_name) for f in fsi_list
                                    if f.face_swap_image_name), None)
                    # At compression 127 the live worker must write quarter steps.
                    compression_seen = (merged is not None and merged.dtype == np.float32
                                        and np.isfinite(merged).all() and merged.min() >= .5
                                        and np.array_equal(merged * 4, np.round(merged * 4)))
                    face_records.append({
                        'faces': len(fsi_list),
                        'landmarks': any(f.face_ulmrks is not None for f in fsi_list),
                        'align_crop': any(f.face_align_image_name for f in fsi_list),
                        'swap_payload': (swapped is not None and swapped.ndim == 3
                                         and swapped.shape[2] == 3 and np.isfinite(swapped).all()),
                        'merged_image': merged is not None,
                        'compression_seen': bool(compression_seen),
                    })
                    if len(face_records) <= 3:
                        sample = swapped if animator else merged
                        if sample is None:
                            sample = bcd.get_image(bcd.get_frame_image_name())
                        _save_frame_sample(sample, out_dir, len(face_records))
                    bcd = merger_bc.read(timeout=0)
                time.sleep(0.005)

        # A selection can restart a worker. Wait for the acknowledged choice.
        control = {}
        probe_cache = {}   # per-EP usability probe results, shared across stages
        remaining = lambda: max(0.0, deadline - time.time())

        from apps.DeepFaceLive.backend.FaceMarker import MarkerType
        from modelhub.runtime import DeviceSpec

        def wait_for(host, condition):
            while time.time() < deadline:
                for b in all_backends:
                    b.process_messages()
                if host.is_started() and condition():
                    return
                time.sleep(.03)
            raise TimeoutError(f'{type(host).__name__}: control not ready')

        def select_device(host):
            cs = host.get_control_sheet()
            wait_for(host, lambda: cs.device.get_choices())
            choices = cs.device.get_choices()
            if torch_pipeline:
                dev = DeviceSpec('torch', torch_pipeline)
            elif host is face_merger:
                dev = _pick_avecl_device(choices)
            else:
                dev = _pick_ort_device(choices, prefer_gpu=not no_cuda, probe_cache=probe_cache)
            if dev is None or dev not in choices:
                raise ValueError(f'{type(host).__name__}: requested backend unavailable')
            if cs.device.get_selected_choice() != dev:
                cs.device.select(dev)
                _wait_settled(host, remaining())
            wait_for(host, lambda: cs.device.get_selected_choice() == dev and not host.is_busy())
            control[type(host).__name__] = {'device': str(dev), 'started_after_select': True}

        select_device(face_detector)
        mk_cs = face_marker.get_control_sheet()
        if mk_cs.marker_type.get_selected_choice() != MarkerType.INSIGHT_2D106:
            mk_cs.marker_type.select(MarkerType.INSIGHT_2D106)
            _wait_settled(face_marker, remaining())
        select_device(face_marker)
        control['FaceMarker']['marker_type'] = 'INSIGHT_2D106'
        if route == 'dfm':
            select_device(face_swap_dfm)
            dfm_cs = face_swap_dfm.get_control_sheet()
            wait_for(face_swap_dfm, lambda: dfm_cs.model.get_choices())
            model = next((m for m in dfm_cs.model.get_choices() if m.get_model_path().is_file()), None)
            if model is None:
                raise ValueError('The DFM route needs a local model in userdata/dfm_models')
            if dfm_cs.model.get_selected_choice() != model:
                dfm_cs.model.select(model)
                _wait_settled(face_swap_dfm, remaining())
            wait_for(face_swap_dfm, lambda: dfm_cs.two_pass.is_enabled() and not face_swap_dfm.is_busy())
            dfm_cs.two_pass.set_flag(True)
            wait_for(face_swap_dfm, dfm_cs.two_pass.get_flag)
        elif route in ('insight', 'animator'):
            host = face_animator if animator else face_swap_insight
            select_device(host)
            sheet = host.get_control_sheet()
            choice = sheet.animatable if animator else sheet.face
            wait_for(host, lambda: 'sample.png' in choice.get_choices())
            choice.select('sample.png')
            wait_for(host, lambda: choice.get_selected_choice() == 'sample.png')
        if not animator:
            select_device(face_merger)
        if real_faces and not animator:
            mg_cs = face_merger.get_control_sheet()
            mg_cs.color_compression.set_number(127)
            wait_for(face_merger, lambda: mg_cs.color_compression.get_number() == 127)
        rejected = [f'{k}: {err}' for k, (ok, err) in probe_cache.items() if not ok and err]
        if rejected:
            control['gpu_devices_rejected'] = rejected

        base_wid = {k: bc._rd.get_write_id() for k, bc in stage_bc.items()}
        phase_b_complete = False
        while time.time() < deadline:
            pump(seconds=0.5)
            if push_done and merger_observed >= frame_idx:
                wids = {k: bc._rd.get_write_id() for k, bc in stage_bc.items()}
                if all(wids[k] - base_wid[k] >= frame_idx for k in stage_bc):
                    phase_b_complete = True
                    break
        if not push_done:
            r.data['push_stalled'] = f'{frame_idx}/{len(frames)} frames pushed ' \
                                     f'(source ring not draining)'

        if received:
            latency = [(end - sent[i]) * 1000 for i, end in received]
            warm = latency[min(5, len(latency) // 2):]
            r.data['ring_timing'] = dict(
                first_ms=latency[0], median_ms=float(np.median(warm)),
                p95_ms=float(np.percentile(warm, 95)), latency_ms=latency,
                warmup=len(latency) - len(warm), elapsed_s=received[-1][1] - sent[0],
            )
        n_frames_with_faces = sum(1 for f in face_records if f['faces'] > 0)
        face_summary = {
            'frames_checked': len(face_records),
            'compression_seen': sum(1 for f in face_records if f['compression_seen']),
            'frames_with_detected_faces': n_frames_with_faces,
            'marker_landmark_inference': sum(1 for f in face_records if f['landmarks']),
            'aligner_crop': sum(1 for f in face_records if f['align_crop']),
            'swap_payload_present': sum(1 for f in face_records if f['swap_payload']),
            'merged_images': sum(1 for f in face_records if f['merged_image']),
        }
        if n_frames_with_faces == 0:
            face_summary['note'] = 'No detections. Use --route to test face processing with sample video frames.'

        # --- per-component verdicts ---
        dfm_models = sorted((userdata / 'dfm_models').glob('*.dfm'))
        expected = frame_idx
        wids = {k: bc._rd.get_write_id() for k, bc in stage_bc.items()}
        produced = {k: wids[k] - base_wid[k] for k in stage_bc}
        r.data['host_status'] = {type(b).__name__: (
            'STARTED' if b.is_started() else 'STARTING' if b.is_starting() else 'STOPPED'
        ) for b in all_backends}
        comps = {}
        for comp, n in produced.items():
            ok = (n >= expected and expected > 0)
            note = ''
            if comp in ('FaceMerger', 'FaceAnimator'):
                ok = ok and (merger_observed >= expected and expected > 0)
            elif comp == 'FaceSwapDFM' and not dfm_models:
                note = 'no .dfm user model in userdata (asset not in repo); stage verified as pass-through'
            elif comp == 'FaceSwapDFM':
                note = f'{len(dfm_models)} .dfm model(s) present in userdata'
            comps[comp] = {
                'bcd_produced': n, 'expected_min': expected,
                'status': 'PASS' if ok else 'FAIL',
                'reason': note if ok else
                          ('no frames were pushed' if expected == 0
                           else f'only {n}/{expected} BCDs produced within timeout'),
            }
        comps['FaceAnimator' if animator else 'FaceMerger']['merger_ring_read_by_pump'] = merger_observed
        comps['StreamOutput'] = {
            'worker_state': 'STOPPED (kept off in S6)',
            'status': 'PASS',
            'reason': 'the smoke pump must be the sole consumer of the merger output ring to '
                      'count BCDs deterministically; StreamOutput is exercised by S7 '
                      '(full app bootstrap)',
        }

        r.data.update({
            'components': comps,
            'control_planes': control,
            'face_path': face_summary,
            'merged_frames_observed': sum(1 for f in face_records if f['merged_image']),
            'frames_pushed': frame_idx,
            'merger_bc_read_by_pump': merger_observed,
            'phase_b_complete': phase_b_complete,
            'elapsed_s': round(time.time() - t0, 1),
        })
        failed = [k for k, v in comps.items() if v['status'] == 'FAIL']
        if [i for i, _ in received] != list(range(n_frames)):
            failed.append('frame_sequence')
        if not phase_b_complete:
            failed.append('phaseB_bcd_flow')
        if real_faces:
            required = ['frames_with_detected_faces', 'marker_landmark_inference',
                        'aligner_crop', 'swap_payload_present']
            if not animator:
                required.extend(['merged_images', 'compression_seen'])
            failed.extend(field for field in required if face_summary[field] != n_frames)
        if failed:
            r.status, r.detail = 'FAIL', f'failed: {failed}'
        else:
            r.status = 'PASS'
            r.detail = (f'all stages produced {frame_idx} BCDs; pump read {merger_observed} from '
                        f'the final ring; {n_frames_with_faces}/{len(face_records)} frames had '
                        f'detected faces ({route}); '
                        f'{time.time() - t0:.1f}s')
    except Exception as exc:
        r.status, r.detail = 'FAIL', f'{exc}\n{traceback.format_exc()}'
    finally:
        # --- graceful finalize (mirrors QLiveSwap.finalize, with hard bounds) ---
        # NOTE: CSWBase.Host.process_messages() only notices a dead worker once
        # the host is STARTED; a worker that dies while STARTING keeps the host
        # in STARTING forever, so every loop below is deadline-bounded.
        try:
            deadline = time.time() + 30
            for b in all_backends:
                while (b.is_starting() or b.is_stopping()) and time.time() < deadline:
                    for bb in all_backends:
                        bb.process_messages()
                    time.sleep(0.05)
                b.save_on_off_state()
                b.stop()
            stuck = [type(b).__name__ for b in all_backends if not b.is_stopped()]
            if stuck:
                r.data['finalize_still_active_after_deadline'] = stuck
                for b in all_backends:
                    if not b.is_stopped():
                        b.stop(force=True)   # physical cleanup for smoke only
            for _ in range(200):
                if all(b.is_stopped() for b in all_backends):
                    break
                for bb in all_backends:
                    bb.process_messages()
                time.sleep(0.05)
            backend_db.finish_pending_jobs()
        except Exception as e:  # noqa: BLE001
            r.data['finalize_error'] = repr(e)
    return r


def _save_frame_sample(image, out_dir: Path, idx: int):
    """Store a small local preview of the actual output for this route."""
    import cv2
    import numpy as np
    if image is None:
        return
    if image.dtype == np.float32:
        image = (image * 255).clip(0, 255).astype(np.uint8)
    cv2.imwrite(str(out_dir / f'smoke_frame_sample_{idx:02d}.png'), image)


# ---------------------------------------------------------------------------
# S7 full app bootstrap (subprocess, real Qt GUI)
# ---------------------------------------------------------------------------

def stage_S7_app_bootstrap(userdata: Path, out_dir: Path, no_cuda: bool,
                           app_seconds: float) -> StageResult:
    r = StageResult('S7', 'app_bootstrap')
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if no_cuda:
        env['NO_CUDA'] = '1'
    cmd = [sys.executable, str(REPO_ROOT / 'main.py'), 'run', 'DeepFaceLive',
           '--userdata-dir', str(userdata)]
    if no_cuda:
        cmd.append('--no-cuda')
    log_path = out_dir / 's7_app_stdout.log'
    err_path = out_dir / 's7_app_stderr.log'
    r.data['command'] = cmd
    try:
        with open(log_path, 'wb') as flog, open(err_path, 'wb') as ferr:
            proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env,
                                    stdout=flog, stderr=ferr,
                                    creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
            try:
                proc.wait(timeout=app_seconds)
                exited_early = True
            except subprocess.TimeoutExpired:
                exited_early = False
                # kill the whole process tree
                subprocess.run(['taskkill', '/PID', str(proc.pid), '/T', '/F'],
                               capture_output=True, timeout=30)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
        stdout = log_path.read_bytes()
        stderr = err_path.read_bytes()
        r.data['stdout_tail'] = stdout[-8000:].decode('utf-8', errors='replace')
        r.data['stderr_tail'] = stderr[-8000:].decode('utf-8', errors='replace')
        if exited_early:
            r.status, r.detail = 'FAIL', 'app process exited before timeout (crash at startup?)'
        else:
            r.status, r.detail = 'PASS', f'app ran {app_seconds:.0f}s without exiting'
    except Exception as e:  # noqa: BLE001
        r.status, r.detail = 'FAIL', f'{e!r}\n{traceback.format_exc()}'
    return r


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='all',
                    choices=['all', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7'])
    ap.add_argument('--userdata', type=Path, default=None)
    ap.add_argument('--out', type=Path, default=None)
    ap.add_argument('--no-cuda', action='store_true')
    ap.add_argument('--frames', type=int, default=30)
    ap.add_argument('--timeout', type=float, default=90.0)
    ap.add_argument('--app-seconds', type=float, default=90.0)
    ap.add_argument('--torch-preload', action='store_true',
                    help='Load Torch first and require the ORT probe to execute on CUDA.')
    ap.add_argument('--torch-pipeline', choices=['cpu', 'cuda'],
                    help='Select Torch in S6. Uses a local DFM unless --route is specified.')
    ap.add_argument('--route', choices=['dfm', 'insight', 'animator'],
                    help='Exercise the selected S6 route on the repository videos.')
    args = ap.parse_args(argv)
    if args.frames < 1:
        ap.error('--frames must be positive')
    if args.torch_pipeline == 'cuda' and args.no_cuda:
        ap.error('CUDA pipeline conflicts with --no-cuda')

    if args.torch_preload:
        global _TORCH_PRELOAD_STATE
        try:
            import torch
            avail = bool(torch.cuda.is_available())
            gpu = None
            if avail:
                try:
                    gpu = torch.cuda.get_device_name(0)
                except Exception:  # noqa: BLE001
                    gpu = None
            cudnn = None
            if avail and torch.backends.cudnn.is_available():
                try:
                    cudnn = torch.backends.cudnn.version()
                except Exception:  # noqa: BLE001
                    cudnn = None
            _TORCH_PRELOAD_STATE = {
                'imported': True,
                'facts': {'torch_version': torch.__version__,
                          'torch_cuda_available': avail,
                          'torch_cuda_runtime': torch.version.cuda if avail else None,
                          'torch_cudnn_version': cudnn,
                          'torch_gpu': gpu},
                'error': None,
            }
        except BaseException as e:  # noqa: BLE001
            _TORCH_PRELOAD_STATE = {'imported': False, 'facts': None,
                                    'error': repr(e)}

    userdata = args.userdata or (REPO_ROOT / '.smoke_userdata')
    out_dir = args.out or (REPO_ROOT / '.smoke_out')
    out_dir.mkdir(parents=True, exist_ok=True)

    want = {'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7'} if args.stage == 'all' else {args.stage}
    results: Dict[str, StageResult] = {}

    if 'S1' in want:
        results['S1'] = stage_S1_imports()
    if 'S2' in want:
        results['S2'] = stage_S2_avecl()
    if 'S3' in want:
        results['S3'] = stage_S3_ort(args.torch_preload)
    if 'S4' in want:
        results['S4'] = stage_S4_assets(userdata)
    if 'S5' in want:
        results['S5'] = stage_S5_ort_session()
    if 'S6' in want:
        results['S6'] = stage_S6_backend_graph(userdata, out_dir, args.no_cuda,
                                                args.frames, args.timeout, args.torch_pipeline, args.route)
    if 'S7' in want:
        results['S7'] = stage_S7_app_bootstrap(userdata, out_dir, args.no_cuda,
                                               args.app_seconds)

    report = {k: {'name': v.name, 'status': v.status, 'detail': v.detail, 'data': v.data}
              for k, v in results.items()}
    report = {
        'meta': {
            'python': sys.version.split()[0],
            'executable': sys.executable,
            'torch_preload': args.torch_preload,
            'torch_preload_state': (_TORCH_PRELOAD_STATE if args.torch_preload else None),
            'no_cuda': args.no_cuda,
            'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        },
        'stages': report,
    }
    (out_dir / 'smoke_report.json').write_text(json.dumps(report, indent=2, default=str))

    print('=' * 70)
    for k in sorted(results):
        v = results[k]
        print(f'[{v.status:8}] {k} {v.name}')
        print(f'           {v.detail}')
    print('=' * 70)
    n_fail = sum(1 for v in results.values() if v.status == 'FAIL')
    print(f'report: {out_dir / "smoke_report.json"}  (fail={n_fail})')
    return 1 if n_fail else 0


if __name__ == '__main__':
    mp.freeze_support()
    sys.exit(main())
