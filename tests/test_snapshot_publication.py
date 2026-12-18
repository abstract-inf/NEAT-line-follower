"""Research snapshots must also publish on Windows with locked directories."""

from pathlib import Path

from research import report_simple_pilot as report


def test_snapshot_uses_manifest_last_fallback_for_locked_directory(tmp_path, monkeypatch):
    def locked(*args, **kwargs):
        raise PermissionError('Directory locked')
    monkeypatch.setattr(Path, 'rename', locked)
    monkeypatch.setattr('run_neat_fast_study.time.sleep', lambda _: None)
    snapshot = report.freeze({'example': b'research input'}, tmp_path)
    restored, _ = report.replay(snapshot)
    assert restored['example'] == b'research input'
    assert (snapshot / 'manifest.json').is_file()
