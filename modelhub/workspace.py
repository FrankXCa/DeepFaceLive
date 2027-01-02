"""Model directories in the active DeepFaceLive workspace."""


def model_dir(userdata, kind):
    """Keep downloads and folder buttons in the same directory on upgrades."""
    current = userdata / 'models' / kind
    legacy = userdata / f'{kind}_models'
    return legacy if legacy.is_dir() and not current.exists() else current


def _model_dirs(folder):
    yield folder
    if folder.parent.name == 'models' and folder.name in ('dfm', 'occlusion'):
        yield folder.parent.parent / f'{folder.name}_models'


def dfm_files(folder):
    """Index by the expected path in the active folder. New files win ties."""
    files = {}
    for directory in _model_dirs(folder):
        for path in directory.glob('*'):
            if path.suffix.lower() == '.dfm' and path.is_file():
                files.setdefault(folder / path.name, path)
    return files


def find_model(folder, name):
    """Reuse a local file from either layout before starting a download."""
    for directory in _model_dirs(folder):
        path = directory / name
        if path.is_file():
            return path
    return None


def engine_dir(dfm_folder):
    # Keep plans in the selected workspace even if a DFM is a symlink.
    if dfm_folder.name == 'dfm_models':
        return model_dir(dfm_folder.parent, 'rt')
    if dfm_folder.name == 'dfm' and dfm_folder.parent.name == 'models':
        return model_dir(dfm_folder.parent.parent, 'rt')
    return dfm_folder / 'rt'
