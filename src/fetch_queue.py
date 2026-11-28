"""Download Berkeley Lab's Queued Up workbook, the source of the queue panel.

The panel is built from one pinned release of the workbook, so every build starts from
the same data. Each download is checked against the SHA-256 in config, which catches a
partial download or a file Berkeley Lab has since replaced. A copy that already matches
is left alone, so the step costs nothing to rerun.
"""

import argparse
import hashlib
from pathlib import Path

import httpx

from src.config import settings

# the workbook is about 16 MB, so it is streamed to disk rather than held in memory.
DOWNLOAD_CHUNK_BYTES = 1 << 20
REQUEST_TIMEOUT_SECONDS = 120.0


def sha256_of(path: Path) -> str:
    """Return the hex SHA-256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(DOWNLOAD_CHUNK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def workbook_is_verified(path: Path) -> bool:
    """Whether the file exists and is the pinned release."""
    return path.exists() and sha256_of(path) == settings.lbnl_workbook_sha256


def fetch_workbook(client: httpx.Client) -> Path:
    """Download the pinned workbook unless a verified copy is already on disk, and return its path."""
    destination = settings.lbnl_workbook_path
    if workbook_is_verified(destination):
        print(f"{destination.name} is already downloaded and matches the pinned checksum")
        return destination
    if destination.exists():
        print(f"{destination.name} does not match the pinned checksum, downloading it again")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # written beside the destination and moved into place only once verified, so an
    # interrupted download never leaves a broken workbook where the panel build looks.
    partial = destination.with_name(destination.name + ".part")
    try:
        with client.stream("GET", settings.lbnl_workbook_url) as response:
            response.raise_for_status()
            with partial.open("wb") as handle:
                for block in response.iter_bytes(DOWNLOAD_CHUNK_BYTES):
                    handle.write(block)
        actual = sha256_of(partial)
        if actual != settings.lbnl_workbook_sha256:
            raise ValueError(
                f"the downloaded workbook has SHA-256 {actual}, not the pinned "
                f"{settings.lbnl_workbook_sha256}. Berkeley Lab may have replaced the file. Check "
                "https://emp.lbl.gov/queues, then update lbnl_workbook_url and lbnl_workbook_sha256 "
                "in src/config.py"
            )
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    partial.replace(destination)
    print(f"downloaded {destination.name}, and it matches the pinned checksum")
    return destination


def main() -> None:
    argparse.ArgumentParser(
        description="Download Berkeley Lab's Queued Up workbook and check its checksum."
    ).parse_args()
    headers = {"User-Agent": settings.pdf_user_agent}
    with httpx.Client(headers=headers, timeout=REQUEST_TIMEOUT_SECONDS, follow_redirects=True) as client:
        try:
            fetch_workbook(client)
        except (httpx.HTTPError, ValueError) as error:
            raise SystemExit(f"could not download the workbook: {error}") from error


if __name__ == "__main__":
    main()
