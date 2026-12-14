from __future__ import annotations
from typing import Dict,Iterable,Mapping,Sequence
import numpy as np
import torch
def build_targets(batch: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    labels = batch["label"].reshape(-1, 1)
    toas = batch["toa"].reshape(-1, 1)
    cur_times = batch["cur_times"]
    valid = batch["valid_mask"] > 0
    # Equations (8)--(10): recover integer 30-fps frame differences BEFORE
    # comparing the closed 1/2/3-second boundaries. This is CPU/CUDA invariant.
    if 'delta_frames' in batch:
        delta = batch['delta_frames'].to(dtype=torch.float64) / 30.0
    else:
        delta = (torch.round(toas.double() * 30) -
                 torch.round(cur_times.double() * 30)) / 30.0
    positive_video = labels > 0.5

    valid_pre_accident = valid & ((~positive_video) | (delta > 0.0))
    future3 = positive_video & (delta > 0.0) & (delta <= 3.0)
    warning = positive_video.expand_as(cur_times)
    intervals = torch.stack(
        [
            positive_video & (delta > 0.0) & (delta <= 1.0),
            positive_video & (delta > 1.0) & (delta <= 2.0),
            positive_video & (delta > 2.0) & (delta <= 3.0),
        ],
        dim=-1,
    )

    # Integer target for the conditional three-class interval classifier.
    # Positions outside Future-3s are deliberately set to -1 because the
    # interval label has no class meaning there and must not contribute L_int.
    interval_class = torch.full_like(cur_times, -1, dtype=torch.long)
    interval_class[intervals[..., 0]] = 0
    interval_class[intervals[..., 1]] = 1
    interval_class[intervals[..., 2]] = 2
    interval_mask = valid_pre_accident & future3

    pm_mask = positive_video & (delta > 0.0) & (delta <= 3.0)
    return {
        "delta": delta,
        "mask": valid_pre_accident.float(),
        "future3": future3.float(),
        "warning": warning.float(),
        "intervals": intervals.float(),
        "interval_class": interval_class,
        "interval_mask": interval_mask.float(),
        "pm_mask": pm_mask.float(),
    }


def precise_targets(batch):
    # Frame differences have exact closed boundaries at 30/60/90 frames.
    frames = batch['delta_frames']
    proxy = dict(batch, toa=torch.zeros_like(batch['toa'], dtype=torch.float64),
                 cur_times=-frames.double()/30.)
    return build_targets(proxy)


def make_batch(info, steps, interval, step_size, hn, device):
    info = info.to(device)
    toa_frames = torch.round(info[:, 6].double()*30).long()
    offsets = torch.arange(steps, device=device)*interval*step_size
    delta = toa_frames[:, None]-offsets[None, :]
    return dict(label=info[:,4].float(), toa=toa_frames.double()/30,
                cur_times=offsets.double().expand(len(info),-1)/30,
                valid_mask=torch.ones(len(info),steps,device=device), delta_frames=delta,
                hard_negative_mask=hn[0].to(device), hard_negative_weight=hn[1].to(device))

