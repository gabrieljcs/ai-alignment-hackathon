"""Check run paths without loading a model or touching any artifacts."""


def require_new_run(path):
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Run output already exists: {path}. Choose a new output directory.")
    for parent in path.parents:
        if parent.exists() or parent.is_symlink():
            if not parent.is_dir():
                raise NotADirectoryError(f"Cannot create run output: {parent} is not a directory.")
            break


def require_run(path):
    if not (path / "manifest.json").is_file():
        raise ValueError(f"No run manifest found in {path}. Choose a run directory under runs/ or your custom output path.")
