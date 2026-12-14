"""DRIVE network/checkpoint container for the supervised paper pipeline.

The name and parameter layout preserve existing initialization checkpoints.
Critic/decoder construction and encoder tying preserve initialization RNG/order;
they are frozen compatibility state, not reinforcement-learning optimizers.
"""
import os
import torch
from .agents import AccidentPolicy, FixationPolicy, QNetwork, StateDecoder
from .utils import hard_update


class SAC:
    def __init__(self, cfg, device=torch.device("cuda")):
        if cfg.arch_type != 'rae' or cfg.type_acc != 'Gaussian' or cfg.type_fix != 'Gaussian':
            raise ValueError('The formal frontend requires RAE and Gaussian pretrained policies')
        self.arch_type = cfg.arch_type
        self.type_acc = cfg.type_acc
        self.type_fix = cfg.type_fix
        self.device = device
        self.dim_state = cfg.dim_state
        self.dim_state_acc = int(0.5 * cfg.dim_state)
        self.dim_state_fix = int(0.5 * cfg.dim_state)
        self.dim_action_acc = cfg.dim_action_acc
        self.dim_action_fix = cfg.dim_action_fix
        self.dim_action = cfg.dim_action_acc + cfg.dim_action_fix
        # Preserve the pretrained construction order and shared parameter layout.
        self.policy_accident, self.policy_fixation, self.critic, self.critic_target = self.create_actor_critics(cfg)
        hard_update(self.critic_target, self.critic)
        self.policy_accident.state_encoder.copy_conv_weights_from(self.critic.state_encoder)
        self.policy_fixation.state_encoder.copy_conv_weights_from(self.critic.state_encoder)
        self.decoder = StateDecoder(cfg.dim_latent, self.dim_state).to(device=self.device)

    def create_actor_critics(self, cfg):
        # create critic networks
        critic = QNetwork(self.dim_state, self.dim_action, cfg.hidden_size, dim_latent=cfg.dim_latent, arch_type=cfg.arch_type).to(device=self.device)
        critic_target = QNetwork(self.dim_state, self.dim_action, cfg.hidden_size, dim_latent=cfg.dim_latent, arch_type=cfg.arch_type).to(self.device)
        # create accident anticipation policy
        dim_state = self.dim_state if cfg.arch_type == 'rae' else self.dim_state_acc
        policy_accident = AccidentPolicy(dim_state, self.dim_action_acc, cfg.hidden_size, 
            dim_latent=cfg.dim_latent, arch_type=cfg.arch_type, policy_type=self.type_acc).to(self.device)
        # create fixation prediction policy
        dim_state = self.dim_state if cfg.arch_type == 'rae' else self.dim_state_fix
        policy_fixation = FixationPolicy(dim_state, self.dim_action_fix, cfg.hidden_size, 
            dim_latent=cfg.dim_latent, arch_type=cfg.arch_type, policy_type=self.type_fix).to(self.device)
        return policy_accident, policy_fixation, critic, critic_target


    def load_models_from_file(self, weight_file):
        if not os.path.isfile(weight_file):
            raise FileNotFoundError("Checkpoint not found: %s"%(weight_file))
        checkpoint = torch.load(weight_file, map_location=self.device, weights_only=False)
        if not isinstance(checkpoint, dict) or 'policy_acc_model' not in checkpoint or 'policy_fix_model' not in checkpoint:
            raise RuntimeError("Invalid DRIVE checkpoint format: %s"%(weight_file))
        load_result = self.policy_accident.load_state_dict(checkpoint['policy_acc_model'], strict=False)
        allowed_missing = {'future3_linear.weight', 'future3_linear.bias'}
        invalid_missing = set(load_result.missing_keys) - allowed_missing
        if invalid_missing or load_result.unexpected_keys:
            raise RuntimeError(
                "Invalid accident policy checkpoint keys: "
                "missing=%s unexpected=%s"%(sorted(invalid_missing), load_result.unexpected_keys)
            )
        if load_result.missing_keys:
            print("=> checkpoint has no Future-3s head; initialized future3_linear from scratch")
        self.policy_fixation.load_state_dict(checkpoint['policy_fix_model'])
        print("=> loaded checkpoint file '{}'".format(weight_file))

