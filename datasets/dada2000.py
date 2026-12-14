"""User-provided DADA-format clips with exact 30-fps accident timestamps."""

from __future__ import annotations

import numpy as np

from datasets.dada_base import DADA2KS
from datasets.split_lists import read_clip_list


class PaperStage1DADA2KS(DADA2KS):
    """DADA-2000 view with the formal Stage-1 data/time protocol.

    ``DADA2KS(data_aug=False)`` de-duplicates rows with the same
    ``(raw_video_id, label)``.  For Stage 1 we retain every pre-defined list row
    from the user's manifest.  This does *not* add
    stochastic image augmentation: the rows already encode distinct 150-frame
    clip windows.

    ``DADA2KS.gather_info`` also floors the positive accident onset to the
    sampled-frame grid.  We keep its original six columns for ``DashCamEnv``
    compatibility and append the exact onset relative to the clip start, in
    seconds, as column 6.
    """

    EXACT_TOA_SECONDS_COLUMN = 6

    def __init__(self, *args, **kwargs):
        # In the legacy dataset implementation, data_aug=True means "retain all
        # list rows"; it does not itself perform random image augmentation.
        kwargs["data_aug"] = True
        super().__init__(*args, **kwargs)

    def get_data_list(self):
        from pathlib import Path
        rows = read_clip_list(Path(self.root_path) / self.phase / (self.phase + '.txt'),
                              interval=self.interval)
        return ([r[0] for r in rows], [r[1] for r in rows],
                [[r[2], r[3]] for r in rows], [r[4] for r in rows])

    def gather_info(self, index):
        legacy = super().gather_info(index).astype(np.float32, copy=False)
        start, _ = self.clips[index]
        if self.labels[index] > 0:
            exact_toa_seconds = (
                float(self.toas[index]) - float(start)
            ) / float(self.fps)
        else:
            exact_toa_seconds = -1.0
        return np.concatenate(
            [legacy, np.asarray([exact_toa_seconds], dtype=np.float32)], axis=0
        )
