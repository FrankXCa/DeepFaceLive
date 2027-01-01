import argparse
import os
import platform
from pathlib import Path

from xlib import appargs as lib_appargs
from xlib import os as lib_os

# onnxruntime==1.8.0 requires CUDA_PATH_V11_2, but 1.8.1 don't
# keep the code if they return that behaviour
# if __name__ == '__main__':
#     if platform.system() == 'Windows':
#         if 'CUDA_PATH' not in os.environ:
#             raise Exception('CUDA_PATH should be set to environ')
#         # set environ for onnxruntime
#         # os.environ['CUDA_PATH_V11_2'] = os.environ['CUDA_PATH']

# from modelhub.onnx import InsightFaceSwap

# x = InsightFaceSwap(InsightFaceSwap.get_available_devices()[0])


# import code
# code.interact(local=dict(globals(), **locals()))


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers()

    run_parser = subparsers.add_parser( "run", help="Run the application.")
    run_subparsers = run_parser.add_subparsers()

    default_userdata = Path(__file__).resolve().parent / 'userdata'

    def run_DeepFaceLive(args):
        from modelhub.runtime import configure_torch_cache
        configure_torch_cache(default_userdata.parent)

        userdata_path = Path(args.userdata_dir)
        if userdata_path == default_userdata:
            from shutil import copytree
            for name in ('samples', 'animatables'):
                source = default_userdata.parent / 'build' / name
                if source.is_dir() and not (userdata_path / name).exists():
                    copytree(source, userdata_path / name)
        lib_appargs.set_arg_bool('NO_CUDA', args.no_cuda)
        lib_appargs.set_arg_bool('DFM_CUDA_GRAPH', args.dfm_cuda_graph)
        lib_appargs.set_arg_bool('TORCH_ONLY', args.torch_only)
        lib_appargs.set_arg_bool('ORT_ONLY', False)
        lib_appargs.set_arg_str('DFL_DEVICE', '')

        from apps.DeepFaceLive.DeepFaceLiveApp import DeepFaceLiveApp
        app = DeepFaceLiveApp(userdata_path=userdata_path)
        if args.launcher and not (args.no_cuda or args.torch_only or args.dfm_cuda_graph):
            if not app.configure_startup():
                return
        else:
            # Probe the optional legacy providers once. Workers inherit the list.
            from xlib import onnxruntime as ort
            ort.get_available_devices_info()

        print('Running DeepFaceLive.')
        app.run()

    p = run_subparsers.add_parser('DeepFaceLive')
    p.add_argument('--launcher', action='store_true',
                   help="Show the startup countdown unless inference options are specified.")
    p.add_argument('--userdata-dir', default=default_userdata, action=fixPathAction,
                   help="Workspace directory (default: userdata alongside main.py).")
    p.add_argument('--no-cuda', action="store_true", default=False, help="Disable CUDA and ROCm devices.")
    p.add_argument('--torch-only', action='store_true',
                   help="Use Torch for neural inference without loading ONNX Runtime.")
    p.add_argument('--dfm-cuda-graph', action='store_true',
                   help="Replay fixed-size Torch DFM inference with CUDA graphs on NVIDIA GPUs.")
    p.set_defaults(func=run_DeepFaceLive)

    dev_parser = subparsers.add_parser("dev")
    dev_subparsers = dev_parser.add_subparsers()

    def run_split_large_files(args):
        from scripts import dev
        dev.split_large_files()

    p = dev_subparsers.add_parser('split_large_files')
    p.set_defaults(func=run_split_large_files)

    def run_merge_large_files(args):
        from scripts import dev
        dev.merge_large_files(delete_parts=args.delete_parts)

    p = dev_subparsers.add_parser('merge_large_files')
    p.add_argument('--delete-parts', action="store_true", default=False)
    p.set_defaults(func=run_merge_large_files)

    def run_extract_FaceSynthetics(args):
        from scripts import dev

        inputdir_path = Path(args.input_dir)
        faceset_path = Path(args.faceset_path)

        dev.extract_FaceSynthetics(inputdir_path, faceset_path)

    p = dev_subparsers.add_parser('extract_FaceSynthetics')
    p.add_argument('--input-dir', default=None, action=fixPathAction, help="FaceSynthetics directory.")
    p.add_argument('--faceset-path', default=None, action=fixPathAction, help="output .dfs path")
    p.set_defaults(func=run_extract_FaceSynthetics)

    train_parser = subparsers.add_parser( "train", help="Train neural network.")
    train_parsers = train_parser.add_subparsers()

    def train_FaceAligner(args):
        lib_os.set_process_priority(lib_os.ProcessPriority.IDLE)
        from apps.trainers.FaceAligner.FaceAlignerTrainerApp import FaceAlignerTrainerApp
        FaceAlignerTrainerApp(workspace_path=Path(args.workspace_dir), faceset_path=Path(args.faceset_path))

    p = train_parsers.add_parser('FaceAligner')
    p.add_argument('--workspace-dir', default=None, action=fixPathAction, help="Workspace directory.")
    p.add_argument('--faceset-path', default=None, action=fixPathAction, help=".dfs path")
    p.set_defaults(func=train_FaceAligner)

    def bad_args(arguments):
        parser.print_help()
        exit(0)
    parser.set_defaults(func=bad_args)

    args = parser.parse_args()
    args.func(args)

class fixPathAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, os.path.abspath(os.path.expanduser(values)))

if __name__ == '__main__':
    main()

# import code
# code.interact(local=dict(globals(), **locals()))
