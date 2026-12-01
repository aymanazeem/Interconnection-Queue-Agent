import re
from pathlib import Path

from src.config import REPO_ROOT

PIN = re.compile(r"^([A-Za-z0-9._-]+)(?:\[[^\]]*\])?==([^\s;#]+)")


def pins(path: Path) -> set[str]:
    """Return the name==version pins in a requirements file, with names normalised."""
    found = [PIN.match(line) for line in path.read_text().splitlines()]
    return {f"{re.sub(r'[-_.]+', '-', pin[1]).lower()}=={pin[2]}" for pin in found if pin}


def test_requirements_txt_pins_each_direct_package_at_its_version() -> None:
    # the checks install requirements.txt only, so a pin changed in requirements.in without
    # make lock would otherwise go unnoticed.
    lines = (REPO_ROOT / "requirements.in").read_text().splitlines()
    entries = [line for line in lines if line.split("#")[0].strip()]
    direct = pins(REPO_ROOT / "requirements.in")
    assert len(direct) == len(entries), "each line of requirements.in should pin one package with =="
    missing = direct - pins(REPO_ROOT / "requirements.txt")
    assert not missing, sorted(missing)
