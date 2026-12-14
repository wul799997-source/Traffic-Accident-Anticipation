"""User-supplied clip manifests; no built-in split membership or sample counts."""
from pathlib import Path
import re


def read_clip_list(path, *, interval=5, expected_steps=30):
    """Read source_id, label, inclusive start/end frames, and accident frame.

    Numeric category/video IDs are required by the frontend metadata and caches.
    Clip identity is (source_id, start_frame), shared with semantic supervision.
    """
    path = Path(path)
    if interval <= 0:
        raise ValueError('Frame interval must be positive')
    rows = []
    seen = set()
    for line_number, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        error = f'{path}:{line_number}'
        if len(fields) != 5:
            raise ValueError(f'{error}: expected five columns')
        source = fields[0]
        if not re.fullmatch(r'(?:0|[1-9][0-9]*)/[0-9]{3}', source):
            raise ValueError(f'{error}: source_id must be numeric category/three-digit video')
        try:
            label, start, end, toa = map(int, fields[1:])
        except ValueError as exc:
            raise ValueError(f'{error}: label and frame columns must be integers') from exc
        if label not in (0, 1) or start < 0 or end < start:
            raise ValueError(f'{error}: invalid label or clip bounds')
        if (label == 0 and toa != -1) or (label == 1 and not start <= toa <= end):
            raise ValueError(f'{error}: invalid accident frame for the label')
        if expected_steps is not None and len(range(start, end + 1, interval)) != expected_steps:
            raise ValueError(f'{error}: clip must produce {expected_steps} sampled frames')
        identity = (source, start)
        if identity in seen:
            raise ValueError(f'{error}: duplicate clip identity {identity}')
        seen.add(identity)
        rows.append((source, label, start, end, toa))
    if not rows:
        raise ValueError(f'{path}: clip list is empty')
    return rows


def first_source_label_indices(dataset):
    """Preserve the evaluation rule: first row for each (source_id, label)."""
    seen, indices = set(), []
    for index, key in enumerate(zip(dataset.data_list, dataset.labels)):
        if key not in seen:
            seen.add(key)
            indices.append(index)
    return indices
