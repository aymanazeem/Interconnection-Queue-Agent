import re
from pathlib import Path

from src.config import REPO_ROOT


def pins(path: Path) -> set[str]:
    """Return the name==version pins in a requirements file, with names normalised."""
    found = re.findall(r"^([A-Za-z0-9._-]+)==([^\s;#]+)", path.read_text(), re.MULTILINE)
    return {f"{re.sub(r'[-_.]+', '-', name).lower()}=={version}" for name, version in found}


def test_requirements_txt_pins_each_direct_package_at_its_version() -> None:
    # the checks install requirements.txt only, so a pin changed in requirements.in without
    # make lock would otherwise go unnoticed.
    direct = pins(REPO_ROOT / "requirements.in")
    missing = direct - pins(REPO_ROOT / "requirements.txt")
    assert direct and not missing, sorted(missing)
