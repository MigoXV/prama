"""Poetry PEP 517 hooks with an opt-in, compiler-free wheel build."""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from poetry.core.factory import Factory
from poetry.core.masonry import api
from poetry.core.masonry.builders.wheel import WheelBuilder

build_sdist = api.build_sdist
build_editable = api.build_editable
prepare_metadata_for_build_editable = api.prepare_metadata_for_build_editable
get_requires_for_build_wheel = api.get_requires_for_build_wheel
get_requires_for_build_sdist = api.get_requires_for_build_sdist
get_requires_for_build_editable = api.get_requires_for_build_editable


def _pure(settings):
    selection = (settings or {}).get("prama-backend", "native")
    if selection not in ("native", "python"):
        raise ValueError("prama-backend must be native or python")
    return selection == "python"


def _portable_builder(root, metadata_directory=None):
    source = Path(__file__).resolve().parent
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copyfile(source / name, root / name)
    target = root / "src/prama"
    shutil.copytree(
        source / "src/prama",
        target,
        ignore=shutil.ignore_patterns(
            "native", "lib", "__pycache__", "*.pyc", "*.so", "*.pyd"
        ),
    )
    notices = target / "native"
    notices.mkdir()
    for name in ("LICENSE.SCTK.md", "DISCLAIMER"):
        shutil.copyfile(source / "src/prama/native" / name, notices / name)
    project = Factory().create_poetry(root, with_groups=False)
    project.package.build_config = {}
    project.package.include = []
    return WheelBuilder(
        project,
        metadata_directory=Path(metadata_directory).resolve()
        if metadata_directory
        else None,
    )


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    if not _pure(config_settings):
        return api.build_wheel(wheel_directory, config_settings, metadata_directory)
    with TemporaryDirectory(prefix="prama-python-wheel-") as tmp:
        return (
            _portable_builder(Path(tmp), metadata_directory)
            .build(Path(wheel_directory).resolve())
            .name
        )


def prepare_metadata_for_build_wheel(metadata_directory, config_settings=None):
    if not _pure(config_settings):
        return api.prepare_metadata_for_build_wheel(metadata_directory, config_settings)
    with TemporaryDirectory(prefix="prama-python-wheel-") as tmp:
        return (
            _portable_builder(Path(tmp)).prepare_metadata(Path(metadata_directory)).name
        )
