import hashlib

import httpx
import pytest

from src.config import settings
from src.fetch_queue import fetch_lbnl_costs, fetch_workbook, workbook_is_verified

WORKBOOK_BYTES = b"pretend workbook bytes"


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    # redirect the data root and pin the checksum of the stand-in bytes.
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "lbnl_workbook_sha256", hashlib.sha256(WORKBOOK_BYTES).hexdigest())
    return settings.lbnl_workbook_path


def _client_serving(content: bytes) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, content=content)))


def _client_that_must_not_be_used() -> httpx.Client:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise AssertionError("a verified workbook must not be downloaded again")

    return httpx.Client(transport=httpx.MockTransport(refuse))


def test_a_verified_copy_is_not_downloaded_again(sandbox) -> None:
    sandbox.parent.mkdir(parents=True)
    sandbox.write_bytes(WORKBOOK_BYTES)
    assert fetch_workbook(_client_that_must_not_be_used()) == sandbox


def test_a_download_with_the_pinned_checksum_is_saved(sandbox) -> None:
    path = fetch_workbook(_client_serving(WORKBOOK_BYTES))
    assert path.read_bytes() == WORKBOOK_BYTES
    assert workbook_is_verified(path)
    assert not list(path.parent.glob("*.part"))


def test_a_download_with_another_checksum_is_refused_and_not_kept(sandbox) -> None:
    with pytest.raises(ValueError, match="not the pinned"):
        fetch_workbook(_client_serving(b"a different release"))
    assert not sandbox.exists()
    assert not list(sandbox.parent.glob("*.part"))


def test_a_copy_that_does_not_match_is_replaced(sandbox) -> None:
    sandbox.parent.mkdir(parents=True)
    sandbox.write_bytes(b"truncated")
    fetch_workbook(_client_serving(WORKBOOK_BYTES))
    assert sandbox.read_bytes() == WORKBOOK_BYTES


def test_the_cost_data_is_checked_against_its_own_pinned_checksum(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "lbnl_costs_sha256", hashlib.sha256(WORKBOOK_BYTES).hexdigest())
    with pytest.raises(ValueError, match="update lbnl_costs_url and lbnl_costs_sha256"):
        fetch_lbnl_costs(_client_serving(b"a different release"))
    assert not settings.lbnl_costs_path.exists()
    path = fetch_lbnl_costs(_client_serving(WORKBOOK_BYTES))
    assert path == settings.lbnl_costs_path
    assert path.read_bytes() == WORKBOOK_BYTES


def test_a_failed_request_raises_and_leaves_nothing(sandbox) -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(404)))
    with pytest.raises(httpx.HTTPStatusError):
        fetch_workbook(client)
    assert not sandbox.exists()


class BreaksPartWay(httpx.SyncByteStream):
    def __iter__(self):
        yield WORKBOOK_BYTES[:5]
        raise httpx.ReadError("connection dropped")


def test_a_download_that_breaks_part_way_leaves_nothing(sandbox) -> None:
    client = httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, stream=BreaksPartWay()))
    )
    with pytest.raises(httpx.ReadError):
        fetch_workbook(client)
    assert not sandbox.exists()
    assert not list(sandbox.parent.glob("*.part"))
