"""The step of crit's wheel build (pyproject.toml's [tool.setuptools.cmdclass]) that keeps the guides' links alive: the
wheel carries the guides (crit/library/guides) without the repository around them, so a link to anything but another
guide goes to its file at the release's tag (crit.techniques.pinned). Setuptools loads this file by its path, before
crit is installed; nothing of crit imports it."""
import importlib.util
from pathlib import Path

from setuptools.command.build_py import build_py

GUIDES = "crit.library.guides"


def techniques():
    """crit.techniques by its path: importing crit would need crit's dependencies here."""
    spec = importlib.util.spec_from_file_location("crit_wheel_techniques", Path(__file__).with_name("techniques.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class BuildPy(build_py):
    def run(self):
        super().run()
        if self.editable_mode:   # an editable install reads the checkout's own files
            return
        guides, pinned = self.distribution.package_data[GUIDES], techniques().pinned
        for guide in guides:
            path = Path(self.build_lib, *GUIDES.split("."), guide)
            if path.suffix == ".md":
                text = pinned(path.read_bytes().decode("utf-8"), guide, {name: name for name in guides},
                              self.distribution.get_version(), Path.cwd())
                path.write_bytes(text.encode("utf-8"))
