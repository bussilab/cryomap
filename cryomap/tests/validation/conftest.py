"""Fixtures of the validation suite (run with ``pytest --validation``).

The EMMIVox scripts are downloaded from GitHub at `EMMIVOX_COMMIT` and cached in
pytest's cache directory. Environment variables:

- ``CRYOMAP_EMMIVOX_SCRIPTS``: local directory holding the scripts (no download);
- ``CRYOMAP_EMMIVOX_REF``: another commit, tag or branch to download.
"""

from __future__ import annotations

import os
import re
import tempfile
import urllib.request
from pathlib import Path

import pytest

EMMIVOX_REPO = "COSBlab/EMMIVox"
EMMIVOX_COMMIT = "81366ab8adaefb6a8279bcbd883df204314c366c"
SCRIPTS = ("cryo-EM_validate.py", "cryo-EM_preprocess.py")


def download(url, path):
    """Write the content at `url` to `path`, atomically (safe with pytest -n)."""
    with urllib.request.urlopen(url, timeout=60) as response:
        content = response.read()
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name)
    with os.fdopen(fd, "wb") as f:
        f.write(content)
    os.replace(tmp, path)


@pytest.fixture(scope="session")
def emmivox_scripts(request) -> Path:
    """Directory holding the EMMIVox scripts of `SCRIPTS`."""
    local = os.environ.get("CRYOMAP_EMMIVOX_SCRIPTS")
    if local:
        directory = Path(local).resolve()  # the scripts run from other directories
        missing = [s for s in SCRIPTS if not (directory / s).exists()]
        if missing:
            pytest.fail(f"CRYOMAP_EMMIVOX_SCRIPTS={local} lacks {missing}")
        return directory

    ref = os.environ.get("CRYOMAP_EMMIVOX_REF", EMMIVOX_COMMIT)
    safe_ref = re.sub(r"[^\w.-]", "_", ref)
    directory = request.config.cache.mkdir(f"emmivox-{safe_ref}")
    is_commit = re.fullmatch(r"[0-9a-f]{40}", ref) is not None  # branches can move
    for name in SCRIPTS:
        path = directory / name
        if is_commit and path.exists():
            continue
        url = f"https://raw.githubusercontent.com/{EMMIVOX_REPO}/{ref}/scripts/{name}"
        try:
            download(url, path)
        except OSError as e:
            pytest.fail(
                f"Could not download {url} ({e}). Set CRYOMAP_EMMIVOX_SCRIPTS to a "
                "local copy of the scripts, or CRYOMAP_EMMIVOX_REF to another ref."
            )
    return directory
