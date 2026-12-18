"""Declare optional archived-run inputs separately from source-only tests."""

import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "requires_archive(path): requires an archived input under the repository root"
    )


def pytest_runtest_setup(item):
    for marker in item.iter_markers("requires_archive"):
        path = item.config.rootpath / marker.args[0]
        if not path.exists():
            pytest.skip(f"Optional research archive is not installed: {marker.args[0]}")
