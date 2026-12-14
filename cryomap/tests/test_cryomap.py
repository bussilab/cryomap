from __future__ import annotations

import sys


def test_cryomap_imported():
    import cryomap  # noqa: F401

    assert "cryomap" in sys.modules
