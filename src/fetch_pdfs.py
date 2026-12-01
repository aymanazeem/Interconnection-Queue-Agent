"""Download PJM study report PDFs, keyed to the queue panel.

Picks active and withdrawn projects from the panel, most recent first, from the
queue windows that have study reports. For each it builds the two candidate PJM
study urls and saves whichever one exists to data/raw/pdfs/{queue_id}.pdf, until
max_pdfs of them are on disk or it has tried pdf_candidates_per_report projects for
each report it wants. Some projects have no study at either url, and PJM answers 404
for those. That is normal, so the fetch moves on to the next project. If PJM's site
can't be reached, or answers with a redirect or any other error, such as a refusal
or a server error, it stops.
--ids fetches named projects instead.

Panel ids are stored uppercase and hyphenated, for example AC2-115, but the PJM
urls use a lowercase, unpunctuated form, ac2115. normalize_pdf_id bridges the two,
and the saved file keeps the panel's own queue_id so later stages can map it back.

An --offline mode covers the case where the network is unavailable. It skips PJM
entirely and just confirms that whatever pdfs already sit in data/raw/pdfs are
readable, which is also what the automatic test exercises.
"""

import argparse
import re
import time
from pathlib import Path

import fitz
import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_fixed

from src.config import settings
from src.ingest_queue import query_projects

IMPACT_STUDY_URL = (
    "https://www.pjm.com/pjmfiles/pub/planning/project-queues/"
    "impact_studies/{pdf_id}_imp.pdf"
)
FEASIBILITY_STUDY_URL = (
    "https://www.pjm.com/pjmfiles/pub/planning/project-queues/"
    "feas_docs/{pdf_id}_fea.pdf"
)

# the pdf file signature, used to reject html error pages that answer with a 200.
PDF_MAGIC = b"%PDF"
# pjm answers 404 for a report it doesn't have. any other error, such as a refusal, a rate limit
# or a server error, says nothing about whether the report exists, so it stops the fetch instead.
# a redirect, which the fetch doesn't follow, stops it too. pjm sent none for any report checked.
NO_REPORT_STATUSES = {404, 410}

# fetch tuning. retries cover transient connection drops, not missing files. the timeout is
# generous because pjm's file server is slow and some studies run to several MB.
REQUEST_TIMEOUT_SECONDS = 60.0
MAX_FETCH_ATTEMPTS = 3
RETRY_WAIT_SECONDS = 2

# the selection takes the most recent projects first, ties broken by queue_id so the same sample
# comes back each run.
CANDIDATE_IDS_SQL = (
    "SELECT queue_id FROM projects "
    "WHERE status IN ('active', 'withdrawn') "
    "AND request_date IS NOT NULL "
    "ORDER BY request_date DESC, queue_id"
)

# newer queue ids name their window before the hyphen, AG1-462 is in AG1. older ones have no
# hyphen and start with the window's letters, T179 is in T. an id that fits neither, such as
# C01-1013, which applied in 2025, has no known window.
NEWER_WINDOW = re.compile(r"([A-Z]+\d)-")
OLDER_WINDOW = re.compile(r"([A-Z]+)\d[^-]*")


def normalize_pdf_id(queue_id: str) -> str:
    """Return the lowercase unpunctuated id the pjm urls use, AC2-115 becomes ac2115."""
    return re.sub(r"[^a-z0-9]", "", queue_id.lower())


def build_study_urls(queue_id: str) -> tuple[str, str]:
    """Return the impact and feasibility study urls for a queue id, impact study first."""
    pdf_id = normalize_pdf_id(queue_id)
    return IMPACT_STUDY_URL.format(pdf_id=pdf_id), FEASIBILITY_STUDY_URL.format(pdf_id=pdf_id)


def queue_window(queue_id: str) -> str | None:
    """Return the PJM queue window a queue id belongs to, AG1 for AG1-462, T for T179."""
    match = NEWER_WINDOW.match(queue_id) or OLDER_WINDOW.fullmatch(queue_id)
    return match.group(1) if match else None


def window_order(window: str) -> tuple[int, str, int]:
    """Sort key that puts PJM's windows in sequence: A to Z, then AA1, AA2, AB1 and so on."""
    letters = window.rstrip("0123456789")
    return len(letters), letters, int(window[len(letters):] or 0)


def select_candidate_queue_ids(limit: int) -> list[str]:
    """Return up to limit active and withdrawn projects from the windows with reports, newest first."""
    last = window_order(settings.pdf_last_window)
    eligible = [
        row["queue_id"]
        for row in query_projects(CANDIDATE_IDS_SQL)
        if (window := queue_window(row["queue_id"])) and window_order(window) <= last
    ]
    return eligible[:limit]


@retry(
    stop=stop_after_attempt(MAX_FETCH_ATTEMPTS),
    wait=wait_fixed(RETRY_WAIT_SECONDS),
    retry=retry_if_exception_type(httpx.TransportError),
    reraise=True,
)
def _get_pdf_bytes(client: httpx.Client, url: str) -> bytes | None:
    """Fetch one url and return its bytes only when the response is actually a pdf."""
    response = client.get(url)
    if response.status_code in NO_REPORT_STATUSES:
        return None
    response.raise_for_status()
    if not response.content.startswith(PDF_MAGIC):
        return None
    return response.content


DOWNLOADED = "downloaded"
ALREADY_DOWNLOADED = "already downloaded"
NO_REPORT = "no report found"
PJM_UNAVAILABLE = "couldn't check PJM's site"
NOT_IN_PANEL = "not in the panel"


def fetch_study_pdf(queue_id: str, client: httpx.Client) -> str:
    """Make sure the study pdf for one queue id sits on disk, and say how it got there, if it did."""
    destination = settings.pdf_raw_dir / f"{queue_id}.pdf"
    if destination.exists():
        return ALREADY_DOWNLOADED
    for url in build_study_urls(queue_id):
        try:
            content = _get_pdf_bytes(client, url)
        except httpx.HTTPStatusError as error:
            response = error.response
            print(f"PJM's site answered {response.status_code} {response.reason_phrase} for {url}")
            return PJM_UNAVAILABLE
        except httpx.HTTPError as error:
            print(f"PJM's site gave no answer for {url} ({type(error).__name__})")
            return PJM_UNAVAILABLE
        time.sleep(settings.pdf_fetch_delay_seconds)
        if content is not None:
            # written beside the destination and moved into place once whole, so an interrupted
            # write never leaves part of a report that a later run would count as downloaded.
            partial = destination.with_name(destination.name + ".part")
            partial.write_bytes(content)
            partial.replace(destination)
            return DOWNLOADED
    return NO_REPORT


def _fetch(queue_ids: list[str], wanted: int | None = None) -> dict[str, int]:
    """Try each queue id in turn, stopping once wanted reports are on disk, and count the outcomes."""
    settings.pdf_raw_dir.mkdir(parents=True, exist_ok=True)
    counts = {DOWNLOADED: 0, ALREADY_DOWNLOADED: 0, NO_REPORT: 0}
    headers = {"User-Agent": settings.pdf_user_agent}
    with httpx.Client(headers=headers, timeout=REQUEST_TIMEOUT_SECONDS, follow_redirects=False) as client:
        for queue_id in queue_ids:
            if wanted is not None and counts[DOWNLOADED] + counts[ALREADY_DOWNLOADED] >= wanted:
                break
            outcome = fetch_study_pdf(queue_id, client)
            print(f"{queue_id}: {outcome}")
            counts[outcome] = counts.get(outcome, 0) + 1
            # every later request would fail too, each after its own timeout, so stop here.
            if outcome == PJM_UNAVAILABLE:
                print("stopped early. try again later, it skips the reports already downloaded.")
                break
    return counts


def fetch_all(max_pdfs: int) -> dict[str, int]:
    """Get max_pdfs reports on disk, from the most recent active and withdrawn projects with one."""
    candidates = select_candidate_queue_ids(max_pdfs * settings.pdf_candidates_per_report)
    return _fetch(candidates, wanted=max_pdfs)


def fetch_named(queue_ids: list[str]) -> dict[str, int]:
    """Fetch the reports of the named projects, once each, skipping any id the panel doesn't hold."""
    known = {row["queue_id"] for row in query_projects("SELECT queue_id FROM projects")}
    queue_ids = list(dict.fromkeys(queue_ids))
    unknown = [queue_id for queue_id in queue_ids if queue_id not in known]
    for queue_id in unknown:
        print(f"{queue_id}: {NOT_IN_PANEL}, check how the panel writes it")
    counts = _fetch([queue_id for queue_id in queue_ids if queue_id in known])
    return {**counts, NOT_IN_PANEL: len(unknown)}


def summarise(counts: dict[str, int]) -> str:
    """One line on the fetch, for example tried 3: 2 downloaded, 0 already downloaded, ..."""
    tried = {outcome: n for outcome, n in counts.items() if outcome != NOT_IN_PANEL}
    outcomes = ", ".join(f"{n} {outcome}" for outcome, n in tried.items())
    line = f"tried {sum(tried.values())}: {outcomes}"
    if counts.get(NOT_IN_PANEL):
        line += f". {counts[NOT_IN_PANEL]} not in the panel, so not tried"
    return line


def is_readable_pdf(path: Path) -> bool:
    """Open a pdf and return whether it parses and has at least one page."""
    try:
        document = fitz.open(path)
    except fitz.FileDataError:
        return False
    try:
        return document.page_count > 0
    finally:
        document.close()


def verify_local_pdfs() -> dict[str, int]:
    """Check every pdf already in the pdf directory and report how many are readable."""
    paths = sorted(settings.pdf_raw_dir.glob("*.pdf"))
    readable = 0
    for path in paths:
        ok = is_readable_pdf(path)
        print(f"{path.name}: {'readable' if ok else 'unreadable'}")
        if ok:
            readable += 1
    return {"checked": len(paths), "readable": readable}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download PJM study report PDFs for the queue panel."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--offline",
        action="store_true",
        help="skip the network and verify the pdfs already on disk instead",
    )
    mode.add_argument(
        "--ids",
        nargs="+",
        metavar="QUEUE_ID",
        help="fetch these projects' reports, with each queue ID written as in the panel",
    )
    args = parser.parse_args()
    if args.offline:
        summary = verify_local_pdfs()
        print(f"checked {summary['checked']}, readable {summary['readable']}")
        return
    counts = fetch_named(args.ids) if args.ids else fetch_all(settings.max_pdfs)
    print(summarise(counts))
    if counts.get(PJM_UNAVAILABLE):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
