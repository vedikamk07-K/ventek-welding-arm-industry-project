"""Installs the transition-row recorder and tags which tests are randomised property tests."""

import pytest

from tests.team1 import recorder


@pytest.fixture(autouse=True)
def _tag_fuzz(request):
    recorder.current["fuzz"] = request.node.fspath.basename == "test_properties.py"
    yield
    recorder.current["fuzz"] = False
