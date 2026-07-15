"""Data loader for UBFC-rPPG dataset.

Reference:
    S. Bobbia, R. Macwan, Y. Benezeth, A. Mansouri, J. Dubois,
    "Unsupervised skin tissue segmentation for remote photoplethysmography",
    Pattern Recognition Letters, 2017.

Dataset structure:
    RawData/
    |-- subject1/
    |   |-- vid.avi
    |   |-- ground_truth.txt
    |-- subject2/
    |   |-- vid.avi
    |   |-- ground_truth.txt
    ...
"""

import glob
import os
import re

import cv2
import numpy as np

from data.base_loader import BaseLoader


class UBFCrPPGLoader(BaseLoader):
    """Data loader for the UBFC-rPPG dataset."""

    def __init__(self, name, data_path, config_data):
        super().__init__(name, data_path, config_data)

    def get_raw_data(self, data_path):
        """Returns data directories under the path."""
        data_dirs = glob.glob(data_path + os.sep + "subject*")
        if not data_dirs:
            raise ValueError(self.dataset_name + " data paths empty!")
        dirs = [{"index": re.search(r'subject(\d+)', data_dir).group(0),
                 "path": data_dir} for data_dir in data_dirs]
        return dirs

    def split_raw_data(self, data_dirs, begin, end):
        """Returns a subset of data dirs, split with begin and end values."""
        if begin == 0 and end == 1:
            return data_dirs
        file_num = len(data_dirs)
        choose_range = range(int(begin * file_num), int(end * file_num))
        return [data_dirs[i] for i in choose_range]

    def preprocess_dataset_subprocess(self, data_dirs, config_preprocess, i):
        """Preprocess a single subject's data."""
        saved_filename = data_dirs[i]['index']

        # Read Frames
        frames = self.read_video(
            os.path.join(data_dirs[i]['path'], "vid.avi"))

        # Read Labels
        bvps = self.read_wave(
            os.path.join(data_dirs[i]['path'], "ground_truth.txt"))

        frames_clips, bvps_clips = self.preprocess(frames, bvps, config_preprocess)
        input_name_list, _ = self.save_multi_process(
            frames_clips, bvps_clips, saved_filename)
        return input_name_list

    @staticmethod
    def read_video(video_file):
        """Reads a video file, returns frames (T, H, W, 3)."""
        VidObj = cv2.VideoCapture(video_file)
        VidObj.set(cv2.CAP_PROP_POS_MSEC, 0)
        success, frame = VidObj.read()
        frames = list()
        while success:
            frame = cv2.cvtColor(np.array(frame), cv2.COLOR_BGR2RGB)
            frame = np.asarray(frame)
            frames.append(frame)
            success, frame = VidObj.read()
        return np.asarray(frames)

    @staticmethod
    def read_wave(bvp_file):
        """Reads a bvp signal file."""
        with open(bvp_file, "r") as f:
            str1 = f.read()
            str1 = str1.split("\n")
            bvp = [float(x) for x in str1[0].split()]
        return np.asarray(bvp)
