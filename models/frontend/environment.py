from gym import spaces, core
import torch
import torch.nn.functional as F
from models.frontend.mlnet import MLNet
from models.frontend.fovea import TorchFovea
from datasets.transforms import scales_to_point
import numpy as np
import os, cv2
import time

class DashCamEnv(core.Env):

    def __init__(self, cfg, device=torch.device('cuda')):
        self.device = device
        self.saliency = cfg.saliency
        if self.saliency == 'MLNet':
            self.observe_model = MLNet(cfg.input_shape)
        else:
            raise NotImplementedError
        self.output_shape = self.observe_model.output_shape
        self.foveal_model = TorchFovea(cfg.input_shape, min(cfg.input_shape) / 6.0, level=5, factor=2, device=device)
        self.len_clip = cfg.len_clip
        self.input_size = cfg.input_shape
        self.image_size = cfg.image_shape
        self.fps = 30 / cfg.frame_interval
        self.step_size = cfg.step_size
        self.state_norm = cfg.state_norm
        self.fusion = cfg.fusion
        if self.fusion != 'static':
            raise ValueError('The formal observation frontend uses static fusion')
        self.rho = cfg.rho
        self.use_salmap = cfg.use_salmap

    def set_model(self, pretrained=False, weight_file=None):
        if pretrained and weight_file is not None:
            assert os.path.exists(weight_file), 'Checkpoint directory does not exist! %s' % weight_file
            ckpt = torch.load(weight_file, map_location=self.device, weights_only=False)
            if self.saliency == 'MLNet':
                self.observe_model.load_state_dict(ckpt['model'])
            else:
                raise NotImplementedError
            self.observe_model.to(self.device)
            self.observe_model.eval()
        else:
            self.observe_model.to(self.device)
            self.observe_model.train()

    def set_data(self, video_data, coord_data, data_info):
        """ video data: (B, T, C, H, W)
            coord_data: (B, T, 2), (x, y)
            data_info: (B, 6), (accID, vid, clip_start, clip_end, label, toa)
        """
        self.video_data = video_data.float().to(self.device, non_blocking=True)
        self.coord_data = coord_data.float().to(self.device, non_blocking=True)
        self.max_steps = (self.video_data.size(1) - self.len_clip + 1) // self.step_size
        self.clsID = data_info[:, 4].to(self.device)
        self.begin_accident = data_info[:, 5].to(self.device) / float(self.fps)
        state = self.reset()
        return state

    def reset(self):
        self.cur_step = 0
        self.next_fixation = None
        if self.use_salmap:
            self.cur_saliency = None
        frame_data = self.video_data[:, self.cur_step * self.step_size:self.cur_step * self.step_size + self.len_clip]
        with torch.no_grad():
            self.cur_state = self.observe(frame_data, fixation=None)
        return self.cur_state.detach()

    def minmax_norm(self, salmap):
        """Normalize the saliency map with min-max
        salmap: (B, 1, H, W)
        """
        batch_size, height, width = (salmap.size(0), salmap.size(2), salmap.size(3))
        salmap_data = salmap.view(batch_size, -1)
        min_vals = salmap_data.min(1, keepdim=True)[0]
        max_vals = salmap_data.max(1, keepdim=True)[0]
        salmap_norm = (salmap_data - min_vals) / (max_vals - min_vals + 1e-06)
        salmap_norm = salmap_norm.view(batch_size, 1, height, width)
        return salmap_norm

    def observe(self, data_input, fixation=None):
        """ 
        data_input: GPU tensor, (B, T, C, H, W)
        fixation: GPU tensor, (B, 2)
        """
        B, T, C, H, W = data_input.size()
        if self.saliency == 'MLNet':
            data_input = data_input.view(B * T, C, H, W)
            saliency_bu, bottom = self.observe_model(data_input, return_bottom=True)
            saliency_bu = self.minmax_norm(saliency_bu)
            assert saliency_bu.size(1) == 1, 'invalid saliency!'
            if fixation is not None:
                data_foveal = self.foveal_model.foveate(data_input, fixation)
                saliency_td = self.observe_model(data_foveal)
                saliency_td = self.minmax_norm(saliency_td)
                rho = self.rho
                saliency = (1 - rho) * saliency_bu + rho * saliency_td
            else:
                saliency = saliency_bu.clone()
            state_max = F.max_pool2d(saliency * bottom, kernel_size=bottom.size()[2:]).squeeze_(dim=-1).squeeze_(dim=-1)
            state_avg = F.avg_pool2d(saliency * bottom, kernel_size=bottom.size()[2:]).squeeze_(dim=-1).squeeze_(dim=-1)
        else:
            raise NotImplementedError
        if self.state_norm:
            state_max = F.normalize(state_max, p=2, dim=1)
            state_avg = F.normalize(state_avg, p=2, dim=1)
        state = torch.cat([state_max, state_avg], dim=1)
        if self.use_salmap:
            self.cur_saliency = saliency.clone()
        return state

    def get_next_state(self, fixation_next, next_step):
        """mask_pred: (B, 2)
        """
        frame_data = self.video_data[:, next_step * self.step_size:next_step * self.step_size + self.len_clip]
        with torch.no_grad():
            next_state = self.observe(frame_data, fixation_next)
        return next_state.detach()

    def step(self, actions, isTraining=False):
        """Fixed causal observation transition; rewards/RL updates are unsupported."""
        if isTraining:
            raise ValueError('The paper pipeline uses fixed observations, not RL rewards')
        score_pred = 0.5 * (actions[:, 0] + 1.0)
        fix_pred = scales_to_point(actions[:, 1:], self.image_size, self.input_size)
        info = {'pred_score': score_pred, 'pred_fixation': fix_pred}
        if self.cur_step < self.max_steps - 1:
            next_state = self.get_next_state(fix_pred, self.cur_step + 1)
        else:
            next_state = self.cur_state.clone()
        self.cur_step += 1
        self.cur_state = next_state.clone()
        return next_state, 0, info
