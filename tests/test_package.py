from importlib.metadata import version

import broker


def test_installed_version_matches_code():
    assert version("gpu-job-broker") == broker.__version__
