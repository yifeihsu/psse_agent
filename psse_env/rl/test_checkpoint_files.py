from pathlib import Path
from unittest.mock import patch

import pytest

from psse_env.rl import checkpoint_files, update


def blocked():
    error = PermissionError("sharing violation")
    error.winerror = 5
    return error


def test_partial_baseline_survives_a_transient_windows_refusal(tmp_path):
    torch = pytest.importorskip("torch")
    target = tmp_path / update.PARTIAL_BASELINE_FILE
    torch.save({"step": 1}, target)
    replace = Path.replace
    attempts = []

    def busy(source, dest):
        assert torch.load(dest, weights_only=True)["step"] == 1
        attempts.append(source)
        if len(attempts) <= 2:
            raise blocked()
        return replace(source, dest)

    with patch.object(Path, "replace", busy), patch.object(checkpoint_files.time, "sleep"):
        update._save_tensors(target, {"step": 2}, torch)
    assert len(attempts) == 3
    assert torch.load(target, weights_only=True)["step"] == 2


@pytest.mark.parametrize("error,attempts", [(blocked(), 6), (PermissionError("permanent"), 1)])
def test_persistent_error_propagates_and_keeps_previous_file(tmp_path, error, attempts):
    target = tmp_path / "state.json"
    target.write_text("previous")
    with patch.object(Path, "replace", side_effect=error) as replace, patch.object(checkpoint_files.time, "sleep"):
        with pytest.raises(PermissionError):
            checkpoint_files.publish(tmp_path / "state.tmp", target)
    assert replace.call_count == attempts
    assert target.read_text() == "previous"
