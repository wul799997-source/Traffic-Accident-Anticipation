#!/usr/bin/env python3
"""Relocate only a cache manifest's MLNet path; preserve every content check."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from scripts.joint_training import stage1_helpers
from utils.checkpoints import sha256
from utils.observation_cache import frontend_contract, ObservationCache, atomic_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache_root', required=True)
    p.add_argument('--output_dir', required=True)
    p.add_argument('--config', default='configs/frontend.yml')
    p.add_argument('--dataset', required=True)
    p.add_argument('--drive_checkpoint', required=True)
    p.add_argument('--visual_checkpoint', default='')
    args = p.parse_args()
    args.micro_batch_size = 4
    output = Path(args.output_dir)
    if output.exists():
        raise FileExistsError(output)
    helper = stage1_helpers()
    cfg = helper.load_runtime_config(args, torch.device('cpu'))
    if cfg.ENV.saliency != 'MLNet':
        raise ValueError('Only the established MLNet protocol is supported')
    cfg.ENV.output_shape = [int(v / 8) for v in cfg.ENV.input_shape]
    from models.frontend.sac.sac import SAC
    agent = SAC(cfg.SAC, device=torch.device('cpu'))
    agent.load_models_from_file(args.drive_checkpoint)
    helper.configure_stage1_drive_encoder(agent)
    current = frontend_contract(cfg, args, agent)
    train, val = helper.setup_raw_video_loaders(cfg, batch_size=4, num_workers=0, seed=2026)
    accepted = []
    # Validate both complete source caches BEFORE creating any output.
    for split, loader in [('train', train), ('val', val)]:
        source = (Path(args.cache_root) / split).resolve()
        manifest = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
        old = manifest['frontend']
        comparable = copy.deepcopy(old)
        comparable['environment']['env_model'] = current['environment']['env_model']
        migration=None
        if comparable != current:
            from utils.cache_migration import prove_frontend_relocation
            migration=prove_frontend_relocation(old,current)
        # The comparison above includes MLNet/DRIVE/config/source/fixation hashes,
        # all preprocessing parameters, and the Torch/CUDA/RNG contracts.
        ObservationCache(source, loader.dataset, old)
        accepted.append((split, source, manifest, loader.dataset,migration))
    output.mkdir(parents=True)
    records = []
    for split, source, manifest, dataset,migration in accepted:
        dest = output / split
        dest.mkdir()
        for filename in ['observations.npy', 'metadata.npz']:
            (dest / filename).symlink_to(source / filename)
        relocated = copy.deepcopy(manifest)
        relocated['frontend'] = current
        atomic_json(dest / 'manifest.json', relocated)
        verified = ObservationCache(dest, dataset, current)
        records.append(dict(split=split, source=str(source),
                            source_manifest_sha256=sha256(source / 'manifest.json'),
                            release_manifest_sha256=sha256(dest / 'manifest.json'),
                            old_visual_path=manifest['frontend']['environment']['env_model'],
                            new_visual_path=current['environment']['env_model'],
                            source_relocation_proof=migration,
                            fingerprint=verified.fingerprint))
    atomic_json(output / 'import_record.json', dict(passed=True,
        changed_manifest_fields=['frontend.environment.env_model','frontend.source_sha256'],
        array_and_metadata='external read-only inputs; byte-identical symlink targets',
        records=records))
    print(json.dumps(dict(passed=True, output=str(output), records=records), indent=2))


if __name__ == '__main__':
    main()
