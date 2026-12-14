import os
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset


class DADA2KS(Dataset):
    def __init__(self, root_path, phase, interval=1, transforms={'image':None, 'salmap': None, 'fixpt': None}, 
                       use_salmap=True, use_fixation=True, data_aug=False):
        self.root_path = root_path
        self.phase = phase  # 'training', 'testing', 'validation'
        self.interval = interval
        self.transforms = transforms
        self.use_salmap = use_salmap
        self.use_fixation = use_fixation
        self.data_aug = data_aug
        self.fps = 30
        self.num_classes = 2
        # read samples list
        self.data_list, self.labels, self.clips, self.toas = self.get_data_list()

    def get_data_list(self):
        list_file = os.path.join(self.root_path, self.phase, self.phase + '.txt')
        assert os.path.exists(list_file), "File does not exist! %s"%(list_file)
        fileIDs, labels, clips, toas = [], [], [], []
        samples_visited, visit_rows = [], []
        with open(list_file, 'r') as f:
            for ids, line in enumerate(f.readlines()):
                sample = line.strip().split(' ')  # e.g.: 1/002 1 0 149 136
                fileIDs.append(sample[0])       # 1/002
                labels.append(int(sample[1]))   # 1: positive, 0: negative
                clips.append([int(sample[2]), int(sample[3])])  # [start frame, end frame]
                toas.append(int(sample[4]))     # time-of-accident (toa)
                sample_id = sample[0] + '_' + sample[1]
                if sample_id not in samples_visited:
                    samples_visited.append(sample_id)
                    visit_rows.append(ids)
        if not self.data_aug:
            fileIDs = [fileIDs[i] for i in visit_rows]
            labels = [labels[i] for i in visit_rows]
            clips = [clips[i] for i in visit_rows]
            toas = [toas[i] for i in visit_rows]
        return fileIDs, labels, clips, toas

    def __len__(self):
        return len(self.data_list)

    def read_video(self, video_file, start, end, toGray=False):
        """Read video frames
        """
        assert os.path.exists(video_file), "Path does not exist: %s"%(video_file)
        # get the video data
        video_data = []
        cap = cv2.VideoCapture(video_file)
        for fid in range(start, end + 1, self.interval):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
            ret, frame = cap.read()
            assert ret, "read video failed! file: %s frame: %d"%(video_file, fid)
            if toGray:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                frame = np.expand_dims(frame, axis=-1)  # (H, W, 1)
            else:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            video_data.append(frame)
        video_data = np.array(video_data, dtype=np.float32)  # 4D tensor
        return video_data

    def gather_info(self, index):
        """Gather info for testing usages
        """
        # video file info
        accident_id = int(self.data_list[index].split('/')[0])
        video_id = int(self.data_list[index].split('/')[1])
        # toa info
        start, end = self.clips[index]
        if self.labels[index] > 0:  # positive sample
            assert self.toas[index] >= start and self.toas[index] <= end, "sample id: %s"%(self.data_list[index])
            toa = int((self.toas[index] - start) / self.interval)
        else:
            toa = int(self.toas[index])  # negative sample (toa=-1)
        data_info = np.array([accident_id, video_id, start, end, self.labels[index], toa], dtype=np.int32)
        return data_info

    def read_coord_arrays(self, coord_file, start, end):
        """ Read coordinate array
        """
        assert os.path.exists(coord_file), "File does not exist: %s"%(coord_file)
        coord_data = []
        with open(coord_file, 'r') as f:
            all_lines = f.readlines()
            for fid in range(start, end + 1, self.interval):
                line = all_lines[fid-1]
                x_coord = int(line.strip().split(',')[0])
                y_coord = int(line.strip().split(',')[1])
                coord_data.append([x_coord, y_coord])
        coord_data = np.array(coord_data, dtype=np.float32)
        return coord_data

    def __getitem__(self, index):
        # clip start and ending
        start, end = self.clips[index]

        # read RGB video (trimmed)
        video_path = os.path.join(self.root_path, self.phase, 'rgb_videos', self.data_list[index] + '.avi')
        video_data = self.read_video(video_path, start, end)
        # gather info
        data_info = self.gather_info(index)
        # pre-process
        if self.transforms['image'] is not None:
            video_data = self.transforms['image'](video_data)  # (T, C, H, W)
        
        # read salmap video (trimmed)
        salmap_data = torch.empty(0)
        if self.use_salmap:
            salmap_path = os.path.join(self.root_path, self.phase, 'salmap_videos', self.data_list[index] + '.avi')
            salmap_data = self.read_video(salmap_path, start, end, toGray=True)
            if self.transforms['salmap'] is not None:
                salmap_data = self.transforms['salmap'](salmap_data)  # (T, 1, H, W)
        
        # read fixation coordinates
        coord_data = torch.empty(0)
        if self.use_fixation:
            coord_file = os.path.join(self.root_path, self.phase, 'coordinate', self.data_list[index] + '_coordinate.txt')
            coord_data = self.read_coord_arrays(coord_file, start, end)
            if self.transforms['fixpt'] is not None:
                coord_data = self.transforms['fixpt'](coord_data)
        
        return video_data, salmap_data, coord_data, data_info
