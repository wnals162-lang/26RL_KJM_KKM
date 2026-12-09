"""Process-safe JSON publication used directly by the experiment study.

Mutable artifacts use unique same-directory temporaries and atomic replace.
Immutable declarations use an exclusive hard-link publication: another writer
can only confirm the same parsed value, never replace an existing declaration.
The JSON formatting/Windows newline behavior matches the original writer.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import time


_RETRY_ATTEMPTS = 40
_RETRY_DELAY_S = .05


def _retry_io(operation):
    """Bounded retries for transient Windows access/share/lock violations."""
    for attempt in range(_RETRY_ATTEMPTS):
        try:
            return operation()
        except OSError as error:
            transient = isinstance(error, PermissionError) or getattr(error, 'winerror', None) in {5, 32, 33}
            if not transient or attempt+1 == _RETRY_ATTEMPTS:
                raise
            time.sleep(_RETRY_DELAY_S)


def _temporary(path, text):
    _retry_io(lambda: path.parent.mkdir(parents=True, exist_ok=True))
    temporary = None
    try:
        # Text mode with newline=None preserves Path.write_text's platform
        # behavior, including CRLF on Windows. No shared config.json.tmp name.
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline=None,
                dir=path.parent, prefix='j_', suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        return temporary
    except BaseException:
        if temporary is not None:
            _retry_io(lambda: temporary.unlink(missing_ok=True))
        raise


def _same_declaration(path, value):
    def read():
        return json.loads(path.read_text(encoding='utf-8'))
    existing = _retry_io(read)
    if existing != value:
        raise ValueError(f'Frozen declaration changed; use a new RunName: {path}')


def atomic_json_save(path, value):
    """Atomically replace a mutable JSON artifact; readers see whole documents."""
    path = Path(path)
    text = json.dumps(value, indent=2, allow_nan=False)
    temporary = _temporary(path, text)
    try:
        _retry_io(lambda: os.replace(temporary, path))
    finally:
        _retry_io(lambda: temporary.unlink(missing_ok=True))


def atomic_json_once(path, value):
    """Publish an immutable declaration once, or confirm an identical value.

    os.link is the no-overwrite commit operation. It either exposes the closed,
    fully written temporary as the final path or reports that another writer
    already published it. Unsupported hard-link filesystems fail closed rather
    than falling back to an unsafe overwrite.
    """
    path = Path(path)
    text = json.dumps(value, indent=2, allow_nan=False)
    try:
        _same_declaration(path, value)
        return
    except FileNotFoundError:
        pass
    temporary = _temporary(path, text)
    try:
        try:
            _retry_io(lambda: os.link(temporary, path))
        except FileExistsError:
            _same_declaration(path, value)
    finally:
        _retry_io(lambda: temporary.unlink(missing_ok=True))


def install_json_io_fix():
    """Patch only umi.study.save/once in this parent or isolated worker."""
    from umi import study
    already = study.save is atomic_json_save and study.once is atomic_json_once
    study.save = atomic_json_save
    study.once = atomic_json_once
    return dict(version='unique_json_atomic_declaration_v1', installed=True, already_installed=already,
        platform=os.name, patched_functions=['umi.study.save', 'umi.study.once'],
        mutable_publication='unique temporary + os.replace', immutable_publication='exclusive os.link + equal-value confirmation',
        immutable_existing_bytes_changed=False, numerical_model_changed=False, configuration_changed=False,
        json_format='json.dumps(indent=2, ensure_ascii=True, allow_nan=False); UTF-8 platform text newlines',
        permission_retry_attempts=_RETRY_ATTEMPTS, permission_retry_delay_s=_RETRY_DELAY_S,
        temporary_name='j_<8 random characters>.tmp in the final file directory',
        adapter_path=str(Path(__file__).resolve()),
        adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
