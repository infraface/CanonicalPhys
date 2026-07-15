"""Data loader for MMPD dataset (Multi-domain Mobile Phone rPPG Dataset).

Reference:
    J. Tang et al., "MMPD: Multi-Domain Mobile Video Physiology Dataset",
    arXiv:2302.03840, 2023.

Dataset structure (after extracting zip files):
    MMPD/
    |-- subject1/
    |   |-- p1_0.mat
    |   |-- p1_1.mat
    |   ...
    |-- subject2/
    |   |-- p2_0.mat
    |   ...

Each .mat file contains:
    - video: (T, H, W, C) float [0,1] — 1800 frames at 30fps, 320x240
    - GT_ppg: (1, T) float64 — BVP ground truth at 30Hz
    - Metadata: light, motion, exercise, skin_color, gender, glasser,
                hair_cover, makeup
"""

import glob
import logging
import os
import re

import cv2
import numpy as np
import scipy.io as sio

from data.base_loader import BaseLoader

logger = logging.getLogger(__name__)


class MMPDLoader(BaseLoader):
    """Data loader for the MMPD dataset."""

    def __init__(self, name, data_path, config_data):
        super().__init__(name, data_path, config_data)

    def get_raw_data(self, data_path):
        """Returns data entries by scanning subject directories for .mat files."""
        subject_dirs = sorted([
            d for d in os.listdir(data_path)
            if os.path.isdir(os.path.join(data_path, d))
            and d.startswith("subject")])

        if not subject_dirs:
            raise ValueError(f"{self.dataset_name}: No subject dirs in {data_path}")

        dirs = []
        for sdir_name in subject_dirs:
            sdir = os.path.join(data_path, sdir_name)
            subj_num = int(re.search(r'subject(\d+)', sdir_name).group(1))
            mat_files = sorted(glob.glob(os.path.join(sdir, "*.mat")))
            for mat_path in mat_files:
                mat_name = os.path.basename(mat_path).replace('.mat', '')
                dirs.append({
                    "index": mat_name,
                    "path": mat_path,
                    "subject": subj_num,
                })

        if not dirs:
            raise ValueError(f"{self.dataset_name}: No .mat files found!")

        return sorted(dirs, key=lambda x: (x['subject'], x['index']))

    def split_raw_data(self, data_dirs, begin, end):
        """Split data by subject to avoid data leakage."""
        if begin == 0 and end == 1:
            return data_dirs

        data_info = {}
        for data in data_dirs:
            subject = data['subject']
            if subject not in data_info:
                data_info[subject] = []
            data_info[subject].append(data)

        subj_list = sorted(data_info.keys())
        num_subjs = len(subj_list)
        subj_range = range(int(begin * num_subjs), int(end * num_subjs))

        data_dirs_new = []
        for i in subj_range:
            data_dirs_new += data_info[subj_list[i]]
        return data_dirs_new

    def preprocess_dataset_subprocess(self, data_dirs, config_preprocess, i):
        """Preprocess a single recording's data."""
        saved_filename = data_dirs[i]['index']
        mat_path = data_dirs[i]['path']

        frames, bvps = self.read_mat(mat_path)

        frames_clips, bvps_clips = self.preprocess(
            frames, bvps, config_preprocess)
        input_name_list, _ = self.save_multi_process(
            frames_clips, bvps_clips, saved_filename)
        return input_name_list

    @staticmethod
    def read_mat(mat_path):
        """Read video frames and BVP from a MMPD .mat file.

        Returns:
            frames: (T, H, W, 3) uint8 RGB
            bvps: (T,) float64
        """
        mat_data = sio.loadmat(mat_path)

        video = mat_data['video']
        # Convert from float [0,1] to uint8 [0,255]
        if video.dtype != np.uint8:
            video = (video * 255).clip(0, 255).astype(np.uint8)

        gt_ppg = mat_data['GT_ppg'].flatten().astype(np.float64)

        # Resample BVP if lengths don't match
        if len(gt_ppg) != video.shape[0]:
            gt_ppg = BaseLoader.resample_ppg(gt_ppg, video.shape[0])

        return video, gt_ppg
