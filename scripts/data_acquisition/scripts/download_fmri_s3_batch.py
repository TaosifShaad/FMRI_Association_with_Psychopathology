
#!/usr/bin/env python3
"""
Resumable S3 batch downloader for HBN fMRIPrep data.

Features:
- Eight parallel HTTP range requests per file
- Processes one file at a time
- Resumes interrupted transfers
- Validates HTTP 206, Content-Range, and Content-Length
- Verifies complete SHA-256 and file size
- Reinjects verified content into existing Git-annex
- Skips locally available content
- Preserves partial transfers across interrupted runs
- Does not delete or overwrite existing valid data

Example:
    See the acquisition README for the required paths.
"""

import argparse
import fcntl
import hashlib
import os
import re
import subprocess
import time
import urllib.error
import urllib.request

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote


# ============================================================
# CONFIGURATION
# ============================================================

BASE_URL = (
    "https://fcp-indi.s3.amazonaws.com/"
    "data/Projects/RBC/HBN_fMRIPrep-Func/"
)

WORKERS = 8

BLOCK_SIZE = 1024 * 1024

MAX_ATTEMPTS = 8

REQUEST_TIMEOUT = 120

MIN_FREE_BYTES = 3 * 1024**3


# ============================================================
# HELPERS
# ============================================================

def run_git(*args):
    result = subprocess.run(
        ["git", *args],
        cwd=REPO,
        text=True,
        capture_output=True,
        check=True,
    )
    return result.stdout.strip()


def get_annex_info(relative):
    key = run_git("annex", "lookupkey", relative)

    match = re.fullmatch(
        r"SHA256E-s(\d+)--([0-9a-fA-F]{64})(\.[^/]*)?",
        key,
    )

    if not match:
        raise RuntimeError(
            f"Unsupported annex key: {key}"
        )

    expected_size = int(match.group(1))
    expected_sha256 = match.group(2).lower()

    return key, expected_size, expected_sha256


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(BLOCK_SIZE), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def check_file(path, expected_size, expected_sha256):
    if not path.is_file():
        return False

    if path.stat().st_size != expected_size:
        return False

    return sha256_file(path) == expected_sha256


def make_ranges(size, workers):
    if size <= 0:
        raise ValueError("File size must be positive")

    workers = min(workers, size)

    base, remainder = divmod(size, workers)

    ranges = []
    start = 0

    for i in range(workers):
        length = base + (1 if i < remainder else 0)
        end = start + length - 1

        ranges.append((i + 1, start, end))

        start = end + 1

    assert start == size

    return ranges


def ensure_free_space(path, required_bytes):
    stat = os.statvfs(path)

    free_bytes = stat.f_bavail * stat.f_frsize

    if free_bytes < required_bytes:
        raise RuntimeError(
            f"Insufficient filesystem space. "
            f"Available={free_bytes}, required={required_bytes}"
        )


# ============================================================
# DOWNLOAD ONE BYTE RANGE
# ============================================================

def download_range(
    url,
    path,
    start,
    end,
    total_size,
):
    expected_length = end - start + 1

    for attempt in range(1, MAX_ATTEMPTS + 1):

        existing = (
            path.stat().st_size
            if path.exists()
            else 0
        )

        if existing == expected_length:
            print(
                f"Range {start}-{end}: already complete",
                flush=True,
            )
            return

        if existing > expected_length:
            raise RuntimeError(
                f"Existing range exceeds expected size: {path}"
            )

        first = start + existing

        headers = {
            "Range": f"bytes={first}-{end}",
            "Accept-Encoding": "identity",
        }

        request = urllib.request.Request(
            url,
            headers=headers,
            method="GET",
        )

        print(
            f"Range {start}-{end}, attempt {attempt}: "
            f"requesting {first}-{end}",
            flush=True,
        )

        try:
            with urllib.request.urlopen(
                request,
                timeout=REQUEST_TIMEOUT,
            ) as response:

                if response.status != 206:
                    raise RuntimeError(
                        f"Expected HTTP 206, got "
                        f"{response.status}"
                    )

                content_range = response.headers.get(
                    "Content-Range", ""
                )

                match = re.fullmatch(
                    r"bytes (\d+)-(\d+)/(\d+)",
                    content_range.strip(),
                )

                if not match:
                    raise RuntimeError(
                        f"Invalid Content-Range: "
                        f"{content_range}"
                    )

                returned_start = int(match.group(1))
                returned_end = int(match.group(2))
                returned_total = int(match.group(3))

                if (
                    returned_start != first
                    or returned_end != end
                    or returned_total != total_size
                ):
                    raise RuntimeError(
                        "Content-Range mismatch: "
                        f"received "
                        f"{returned_start}-{returned_end}/"
                        f"{returned_total}, expected "
                        f"{first}-{end}/{total_size}"
                    )

                content_length = response.headers.get(
                    "Content-Length"
                )

                remaining = end - first + 1

                if content_length is not None:
                    if int(content_length) != remaining:
                        raise RuntimeError(
                            "Content-Length mismatch"
                        )

                with path.open("ab") as output:

                    while remaining > 0:
                        chunk = response.read(
                            min(BLOCK_SIZE, remaining)
                        )

                        if not chunk:
                            raise OSError(
                                "Connection closed before "
                                "range completed"
                            )

                        output.write(chunk)

                        remaining -= len(chunk)

            actual_size = path.stat().st_size

            if actual_size != expected_length:
                raise OSError(
                    f"Range incomplete: "
                    f"{actual_size}/{expected_length}"
                )

            print(
                f"Range {start}-{end}: COMPLETE",
                flush=True,
            )
            return

        except (
            OSError,
            TimeoutError,
            urllib.error.URLError,
        ) as exc:

            print(
                f"Range {start}-{end}: "
                f"attempt {attempt} failed: {exc}",
                flush=True,
            )

            if attempt == MAX_ATTEMPTS:
                raise

            time.sleep(min(attempt * 5, 30))

    raise RuntimeError(
        f"Range {start}-{end} failed after retries"
    )


# ============================================================
# DOWNLOAD AND VERIFY A FILE
# ============================================================

def download_file(
    url,
    stage,
    expected_size,
    expected_sha256,
):
    assembled = stage / "verified_content"

    if assembled.exists():
        print(
            "Checking previously assembled content...",
            flush=True,
        )

        if check_file(
            assembled,
            expected_size,
            expected_sha256,
        ):
            print(
                "Existing staged content verified",
                flush=True,
            )
            return assembled

        raise RuntimeError(
            "Existing staged file failed verification. "
            "Refusing to overwrite it."
        )

    ensure_free_space(
        stage,
        max(MIN_FREE_BYTES, 2 * expected_size),
    )

    ranges = make_ranges(expected_size, WORKERS)

    def fetch(item):
        number, start, end = item

        part = stage / f"part_{number:02d}.bin"

        download_range(
            url,
            part,
            start,
            end,
            expected_size,
        )

        expected_length = end - start + 1

        if part.stat().st_size != expected_length:
            raise RuntimeError(
                f"Range {number}: incorrect file size"
            )

    started = time.monotonic()

    with ThreadPoolExecutor(
        max_workers=WORKERS
    ) as executor:
        list(executor.map(fetch, ranges))

    elapsed = time.monotonic() - started

    print(
        f"All ranges downloaded in {elapsed:.1f}s",
        flush=True,
    )

    print(
        f"Aggregate throughput: "
        f"{expected_size / max(elapsed, 0.01) / 1024:.2f} "
        "KiB/s",
        flush=True,
    )

    temp = stage / "assembling"

    if temp.exists():
        raise RuntimeError(
            f"Existing assembly file: {temp}. "
            "Inspect before retrying."
        )

    digest = hashlib.sha256()
    total = 0

    with temp.open("xb") as output:

        for number, _, _ in ranges:

            part = stage / f"part_{number:02d}.bin"

            with part.open("rb") as source:

                while True:
                    chunk = source.read(BLOCK_SIZE)

                    if not chunk:
                        break

                    output.write(chunk)
                    digest.update(chunk)

                    total += len(chunk)

    actual_sha256 = digest.hexdigest()

    print(
        f"Reconstructed size: {total}",
        flush=True,
    )
    print(
        f"Expected SHA-256: {expected_sha256}",
        flush=True,
    )
    print(
        f"Actual SHA-256:   {actual_sha256}",
        flush=True,
    )

    if total != expected_size:
        raise RuntimeError(
            "Final file size mismatch"
        )

    if actual_sha256 != expected_sha256:
        raise RuntimeError(
            "Final SHA-256 mismatch"
        )

    os.replace(temp, assembled)

    print(
        "SUCCESS: Staged file verified",
        flush=True,
    )

    return assembled


# ============================================================
# PROCESS ONE ANNEXED FILE
# ============================================================

def process_file(relative, batch_dir):
    relative_path = Path(relative)

    if (
        relative_path.is_absolute()
        or ".." in relative_path.parts
        or len(relative_path.parts) < 3
        or not relative_path.parts[0].startswith("sub-")
    ):
        raise RuntimeError(
            f"Unsafe manifest path: {relative}"
        )

    target = REPO / relative_path

    if not target.is_symlink():
        raise RuntimeError(
            "Target is not an annex symlink: "
            f"{relative}"
        )

    key, expected_size, expected_sha256 = (
        get_annex_info(relative)
    )

    if target.is_file():
        print(
            f"SKIP: Already downloaded: {relative}",
            flush=True,
        )
        return "skipped"

    stage = batch_dir / key
    stage.mkdir(parents=True, exist_ok=True)

    url = BASE_URL + quote(key, safe="")

    print(
        f"Annex key: {key}",
        flush=True,
    )
    print(
        f"Expected size: {expected_size} bytes",
        flush=True,
    )

    assembled = download_file(
        url,
        stage,
        expected_size,
        expected_sha256,
    )

    print(
        f"Reinjecting into Git-annex: {relative}",
        flush=True,
    )

    subprocess.run(
        [
            "git",
            "annex",
            "reinject",
            str(assembled),
            relative,
        ],
        cwd=REPO,
        check=True,
    )

    if not target.is_file():
        raise RuntimeError(
            "Git-annex content unavailable after "
            f"reinjection: {relative}"
        )

    present = run_git(
        "annex",
        "find",
        "--in=here",
        "--",
        relative,
    )

    if relative not in present.splitlines():
        raise RuntimeError(
            "Git-annex does not report content locally: "
            f"{relative}"
        )

    print(
        f"SUCCESS: REINJECTED {relative}",
        flush=True,
    )

    return "downloaded"


# ============================================================
# RUN ONE BATCH
# ============================================================

def main():
    global REPO
    parser = argparse.ArgumentParser()
    parser.add_argument("--derivative-repo", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--staging", required=True, type=Path)

    parser.add_argument(
        "--batch",
        required=True,
        help="Example: batch_00",
    )

    args = parser.parse_args()
    REPO = args.derivative_repo.resolve()

    if not re.fullmatch(
        r"batch_\d{2,3}",
        args.batch,
    ):
        raise ValueError(
            "Invalid batch name"
        )

    manifest = args.manifest

    if not manifest.is_file():
        raise FileNotFoundError(manifest)

    paths = [
        line.strip()
        for line in manifest.read_text().splitlines()
        if line.strip()
    ]

    if not paths:
        raise RuntimeError(
            "Batch manifest is empty"
        )

    if len(paths) != len(set(paths)):
        raise RuntimeError(
            "Duplicate paths in batch manifest"
        )

    batch_dir = args.staging.resolve() / args.batch
    batch_dir.mkdir(parents=True, exist_ok=True)

    lock_path = batch_dir / ".lock"

    with lock_path.open("w") as lock:

        fcntl.flock(
            lock,
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )

        print(
            f"Batch: {args.batch}",
            flush=True,
        )
        print(
            f"Files in batch: {len(paths)}",
            flush=True,
        )
        print(
            f"Parallel connections per file: {WORKERS}",
            flush=True,
        )

        counts = {
            "downloaded": 0,
            "skipped": 0,
        }

        for index, relative in enumerate(
            paths, start=1
        ):

            print(
                "\n" + "=" * 65,
                flush=True,
            )
            print(
                f"[{index}/{len(paths)}] {relative}",
                flush=True,
            )

            result = process_file(
                relative,
                batch_dir,
            )

            counts[result] += 1

        print(
            "\n========== BATCH SUCCESS ==========",
            flush=True,
        )
        print(
            f"Downloaded: {counts['downloaded']}",
            flush=True,
        )
        print(
            f"Skipped: {counts['skipped']}",
            flush=True,
        )
        print(
            f"Total: {len(paths)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
