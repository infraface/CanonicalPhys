"""Data loader for PURE dataset.

Reference:
    Stricker, R., Mueller, S., Gross, H.-M.
    Non-contact Video-based Pulse Rate Measurement on a Mobile Service Robot
    Proc. 23st IEEE Int. Symposium on Robot and Human Interactive Communication
    (Ro-Man 2014), Edinburgh, Scotland, UK, pp. 1056-1062, IEEE 2014.

Dataset structure:
    RawData/
    |-- 01-01/
    |   |-- 01-01/
    |   |   |-- Image00000.png
    |   |   |-- Image00001.png
    |   |   ...
    |   |-- 01-01.json
    |-- 01-02/
    |   |-- 01-02/
    |   |-- 01-02.json
    ...
"""

import glob
import json
import os
import re

import cv2
import numpy as np

from data.base_loader import BaseLoader


class PURELoader(BaseLoader):
    """Data loader for the PURE dataset."""

    def __init__(self, name, data_path, config_data):
        super().__init__(name, data_path, config_data)

    def get_raw_data(self, data_path):
        """Returns data directories under the path."""
        data_dirs = [d for d in glob.glob(data_path + os.sep + "*-*")
                     if os.path.isdir(d)]
        if not data_dirs:
            raise ValueError(self.dataset_name + " data paths empty!")
        dirs = list()
        for data_dir in data_dirs:
            subject_trail_val = os.path.split(data_dir)[-1].replace('-', '')
            index = int(subject_trail_val)
            subject = int(subject_trail_val[0:2])
            dirs.append({"index": index, "path": data_dir, "subject": subject})
        return dirs

    def split_raw_data(self, data_dirs, begin, end):
        """Returns a subset of data dirs, ensuring no overlapping subjects."""
        if begin == 0 and end == 1:
            return data_dirs

        data_info = dict()
        for data in data_dirs:
            subject = data['subject']
            if subject not in data_info:
                data_info[subject] = []
            data_info[subject].append(data)

        subj_list = sorted(data_info.keys())
        num_subjs = len(subj_list)

        subj_range = list(range(int(begin * num_subjs), int(end * num_subjs)))

        data_dirs_new = []
        for i in subj_range:
            subj_num = subj_list[i]
            data_dirs_new += data_info[subj_num]

        return data_dirs_new

    def preprocess_dataset_subprocess(self, data_dirs, config_preprocess, i):
        """Preprocess a single trial's data."""
        filename = os.path.split(data_dirs[i]['path'])[-1]
        saved_filename = data_dirs[i]['index']

        # Read Frames (PNGs are directly in the subject directory)
        frames = self.read_video(
            os.path.join(data_dirs[i]['path'], ""))

        # Read Labels (JSON is in the parent directory alongside the subject dir)
        parent_dir = os.path.dirname(data_dirs[i]['path'])
        bvps = self.read_wave(
            os.path.join(parent_dir, f"{filename}.json"))

        target_length = frames.shape[0]
        bvps = BaseLoader.resample_ppg(bvps, target_length)
        frames_clips, bvps_clips = self.preprocess(frames, bvps, config_preprocess)
        input_name_list, _ = self.save_multi_process(
            frames_clips, bvps_clips, saved_filename)
        return input_name_list

    @staticmethod
    def read_video(video_file):
        """Reads PNG frames from a directory, returns frames (T, H, W, 3)."""
        frames = list()
        all_png = sorted(glob.glob(video_file + '*.png'))
        for png_path in all_png:
            img = cv2.imread(png_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            frames.append(img)
        return np.asarray(frames)

    @staticmethod
    def read_wave(bvp_file):
        """Reads a bvp signal file (JSON format)."""
        with open(bvp_file, "r") as f:
            labels = json.load(f)
            waves = [label["Value"]["waveform"]
                     for label in labels["/FullPackage"]]
        return np.asarray(waves)
