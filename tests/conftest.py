import pytest

from tests.toydata import write_training_set


@pytest.fixture
def toy_set(tmp_path):
    """The toy training set as base/train; returns the split directory."""
    return write_training_set(tmp_path, "base", "train")
