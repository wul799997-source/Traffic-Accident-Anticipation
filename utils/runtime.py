from __future__ import annotations
from typing import Dict,Iterable,Mapping,Sequence
import numpy as np
import torch
import os,argparse,yaml,random
from pathlib import Path
from easydict import EasyDict
from torch.utils.data import DataLoader
from torchvision import transforms
from models.frontend.environment import DashCamEnv
from models.frontend.sac.sac import SAC
from datasets.dada2000 import PaperStage1DADA2KS
from datasets.transforms import ProcessImages,ProcessFixations
PROJECT_ROOT=str(Path(__file__).resolve().parents[1])
def _resolve_path(path: str, *, base_dir: str | None = None) -> str:
    path = os.path.expanduser(path)
    if os.path.isabs(path):
        return path
    candidates = []
    if base_dir:
        candidates.append(os.path.join(base_dir, path))
    candidates.append(os.path.join(PROJECT_ROOT, path))
    candidates.append(os.path.abspath(path))
    for candidate in candidates:
        if os.path.exists(candidate):
            return os.path.abspath(candidate)
    # Return a deterministic absolute path for a useful error message.
    return os.path.abspath(candidates[0] if candidates else path)


def load_runtime_config(args: argparse.Namespace, device: torch.device) -> EasyDict:
    config_path = _resolve_path(args.config)
    if not os.path.isfile(config_path):
        raise FileNotFoundError(config_path)
    with open(config_path, "r", encoding="utf-8") as handle:
        cfg = EasyDict(yaml.safe_load(handle))

    cfg.ENV.data_path = os.path.abspath(os.path.expanduser(args.dataset))
    cfg.ENV.batch_size = int(args.micro_batch_size)
    # Stage 1 uses the explicit clip rows listed by DADA-2000.  The legacy
    # DADA2KS ``data_aug`` flag conflates two different concepts: when False it
    # de-duplicates rows by (raw_video_id, label), while when True it preserves
    # every pre-defined clip row.  The formal Stage-1 loader below uses a
    # dedicated dataset view that preserves all user-supplied rows without
    # introducing any additional image transform augmentation.
    cfg.ENV.data_aug = False  # kept for legacy components; Stage-1 loader ignores it

    cfg.SAC.image_shape = cfg.ENV.image_shape
    cfg.SAC.input_shape = cfg.ENV.input_shape
    cfg.SAC.batch_size = int(args.micro_batch_size)


    config_dir = os.path.dirname(config_path)
    visual = getattr(args, 'visual_checkpoint', '')
    cfg.ENV.env_model = (_resolve_path(visual) if visual else
                         _resolve_path(str(cfg.ENV.env_model), base_dir=config_dir))
    cfg.device = device
    cfg._config_path = config_path
    return cfg


def setup_raw_video_loaders(
    cfg: EasyDict,
    *,
    batch_size: int,
    num_workers: int,
    seed: int,
    phases: Sequence[str] = ("training", "validation"),
) -> tuple:
    transform_dict = {
        "image": transforms.Compose(
            [
                ProcessImages(
                    cfg.ENV.input_shape,
                    mean=[0.218, 0.220, 0.209],
                    std=[0.277, 0.280, 0.277],
                )
            ]
        ),
        "salmap": transforms.Compose([ProcessImages(cfg.ENV.output_shape)]),
        "fixpt": transforms.Compose(
            [ProcessFixations(cfg.ENV.input_shape, cfg.ENV.image_shape)]
        ),
    }

    if not phases or any(p not in ('training', 'validation', 'testing') for p in phases):
        raise ValueError('Choose training, validation and/or testing manifests')
    data = [PaperStage1DADA2KS(cfg.ENV.data_path, phase,
            interval=cfg.ENV.frame_interval, transforms=transform_dict,
            use_salmap=cfg.ENV.use_salmap) for phase in phases]

    generator = torch.Generator()
    generator.manual_seed(int(seed))

    def worker_init_fn(worker_id: int) -> None:
        worker_seed = int(seed) + int(worker_id)
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    return tuple(DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=(phase == 'training'),
        drop_last=False,
        num_workers=int(num_workers),
        pin_memory=False,
        generator=generator if phase == 'training' else None,
        worker_init_fn=worker_init_fn if int(num_workers) > 0 else None,
    ) for phase, dataset in zip(phases, data))


def _isolate_accident_state_encoder(agent: SAC) -> None:
    """Break the repository's RAE parameter sharing for the accident encoder.

    SAC.__init__ ties the Linear weights of the accident/fixation/critic
    StateEncoder objects by reference.  Stage 1 is supposed to update the shared
    *accident-state* encoder while keeping the fixation path frozen.  Without
    this clone, changing policy_accident.state_encoder would silently change the
    fixation encoder as well.
    """

    if getattr(agent, "arch_type", "") != "rae":
        return
    encoder = agent.policy_accident.state_encoder.encoder
    for layer in encoder:
        if isinstance(layer, torch.nn.Linear):
            layer.weight = torch.nn.Parameter(layer.weight.detach().clone())
            if layer.bias is not None:
                layer.bias = torch.nn.Parameter(layer.bias.detach().clone())


def configure_stage1_drive_encoder(agent: SAC) -> list[torch.nn.Parameter]:
    """Freeze legacy DRIVE heads and enable only the shared accident encoder."""

    _isolate_accident_state_encoder(agent)
    modules = [agent.policy_accident, agent.policy_fixation, agent.critic, agent.critic_target]
    if getattr(agent, "decoder", None) is not None:
        modules.append(agent.decoder)
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad_(False)

    trainable_prefixes = ("state_encoder.", "linear1.", "linear2.", "lstm_cell.")
    selected: list[torch.nn.Parameter] = []
    selected_names: list[str] = []
    seen: set[int] = set()
    for name, parameter in agent.policy_accident.named_parameters():
        if name.startswith(trainable_prefixes):
            parameter.requires_grad_(True)
            if id(parameter) not in seen:
                selected.append(parameter)
                selected_names.append(name)
                seen.add(id(parameter))

    if not selected:
        raise RuntimeError("No shared AccidentPolicy encoder parameters were selected.")

    agent.policy_fixation.eval()
    agent.critic.eval()
    agent.critic_target.eval()
    print("trainable_shared_encoder_parameters=%d" % sum(p.numel() for p in selected))
    print("trainable_shared_encoder_names=" + ",".join(selected_names))
    return selected


def unroll_shared_states(
    env: DashCamEnv,
    agent: SAC,
    video_data: torch.Tensor,
    coord_data: torch.Tensor,
    data_info: torch.Tensor,
    *,
    require_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Causally unroll h_1:T directly from raw video.

    Returns:
        hidden:     [B,T,64]
        labels:     [B]
        toas:       [B] exact accident-onset seconds relative to clip start
        cur_times:  [B,T] with t_j = j * step_size / fps
        valid_mask: [B,T] (all observations generated by env are valid)
    """

    state = env.set_data(video_data, coord_data, data_info)
    batch_size = int(video_data.shape[0])
    hidden_size = int(agent.policy_accident.lstm_cell.hidden_size)
    rnn_state = (
        torch.zeros(batch_size, hidden_size, device=env.device),
        torch.zeros(batch_size, hidden_size, device=env.device),
    )
    hidden_steps = []

    for _ in range(int(env.max_steps)):
        state_max = state[:, : agent.dim_state_acc]
        state_avg = state[:, agent.dim_state_acc :]
        acc_state = state if agent.arch_type == "rae" else state_max
        fix_state = state if agent.arch_type == "rae" else state_avg

        if require_grad:
            mean_acc, _, rnn_state, _, aux = agent.policy_accident(
                acc_state,
                rnn_state,
                detach=False,
                return_feature=True,
            )
        else:
            with torch.no_grad():
                mean_acc, _, rnn_state, _, aux = agent.policy_accident(
                    acc_state,
                    rnn_state,
                    detach=False,
                    return_feature=True,
                )
        hidden_steps.append(aux["acc_hidden"])

        # Online state transition uses the same frozen fixation policy and
        # detached accident action as the existing DRIVE inference path.
        with torch.no_grad():
            _, _, fixation_mean = agent.policy_fixation.sample(fix_state)
            if agent.policy_accident.policy_type == "Gaussian":
                accident_action = (
                    torch.tanh(mean_acc.detach()) * agent.policy_accident.action_scale
                    + agent.policy_accident.action_bias
                )
            else:
                accident_action = mean_acc.detach()
            actions = torch.cat([accident_action, fixation_mean.detach()], dim=1)
            state, _, _ = env.step(actions, isTraining=False)

    hidden = torch.stack(hidden_steps, dim=1)
    labels = env.clsID.float()
    if data_info.ndim != 2 or data_info.shape[1] <= PaperStage1DADA2KS.EXACT_TOA_SECONDS_COLUMN:
        raise RuntimeError(
            "Stage-1 dataset must provide exact TOA seconds in data_info column 6. "
            f"Got data_info shape={tuple(data_info.shape)}"
        )
    # Do not use env.begin_accident here: the legacy environment derives it
    # from a sampled-grid TOA index and therefore floors the original 30-fps
    # annotation.  Stage-1 temporal labels use the exact annotation instead.
    toas = data_info[:, PaperStage1DADA2KS.EXACT_TOA_SECONDS_COLUMN].to(
        env.device, dtype=torch.float32
    )
    steps = int(env.max_steps)
    cur_time_1d = (
        torch.arange(steps, device=env.device, dtype=torch.float32)
        * float(env.step_size)
        / float(env.fps)
    )
    cur_times = cur_time_1d.unsqueeze(0).expand(batch_size, -1)
    valid_mask = torch.ones(batch_size, steps, device=env.device, dtype=torch.float32)
    return hidden, labels, toas, cur_times, valid_mask

