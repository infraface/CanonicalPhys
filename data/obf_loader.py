"""Data loader for OBF (Oulu Bio-Face) dataset.

Reference:
    X. Li, J. Chen, G. Zhao, M. Pietikainen,
    "Remote Heart Rate Measurement from Face Videos under Realistic Situations",
    CVPR 2014.

Dataset structure:
    OBF-database/
    |-- OBF_video/
    |   |-- 001_RGB_1.avi
    |   |-- 001_RGB_2.avi
    |   |-- 002_RGB_1.avi
    |   ...
    |-- OBF OY Bio/               # .mat files with biosignal data
    |   |-- 001_1.mat             # or 001_Name_1.mat
    |   |-- 001_2.mat
    |   ...
    |-- obf-gt/                   # Raw text ground truth files
    |   |-- 001_Jingang_1.txt
    |   |-- 001_Jingang_2.txt
    |   ...

Video: 60fps, 1080x1920 resolution, ~300s per recording
Ground truth (.mat): Biosignal_Cropped has 4 columns at 256 SPS:
    [time, EEG(256Hz), BVP(128Hz, duplicated pairs), RSP(32Hz)]
    Biosignal_Cropped is already aligned/cropped to match video duration.

100 subjects x 2 sessions = 200 recordings total.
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


class OBFLoader(BaseLoader):
    """Data loader for the OBF (Oulu Bio-Face) dataset."""

    # OBF video native frame rate
    VIDEO_FPS = 60
    # BVP sampling rate within the 256 SPS .mat data (duplicated in pairs)
    BVP_NATIVE_SPS = 128
    # Full sampling rate of .mat data
    MAT_SPS = 256

    def __init__(self, name, data_path, config_data):
        super().__init__(name, data_path, config_data)

    def get_raw_data(self, data_path):
        """Returns data entries by scanning the OBF_video directory.

        Each entry maps a video file to its corresponding .mat ground truth file.
        """
        video_dir = os.path.join(data_path, "OBF_video")
        mat_dir = os.path.join(data_path, "OBF OY Bio")

        video_files = sorted(glob.glob(os.path.join(video_dir, "*_RGB_*.avi")))
        if not video_files:
            raise ValueError(f"{self.dataset_name}: No video files found in {video_dir}")

        # Build lookup for .mat files: (subj_id, session) -> mat_path
        mat_files = os.listdir(mat_dir)
        mat_lookup = {}
        for mf in mat_files:
            if not mf.endswith('.mat'):
                continue
            name_no_ext = mf.replace('.mat', '')
            parts = name_no_ext.split('_')
            subj_id = parts[0]
            session = parts[-1]  # session is always the last part
            mat_lookup[(subj_id, session)] = os.path.join(mat_dir, mf)

        dirs = []
        for video_path in video_files:
            video_name = os.path.basename(video_path).replace('.avi', '')
            # Parse: {subj_id}_RGB_{session}
            match = re.match(r'(\d+)_RGB_(\d+)', video_name)
            if not match:
                logger.warning(f"Could not parse video filename: {video_name}")
                continue
            subj_id = match.group(1)
            session = match.group(2)

            mat_path = mat_lookup.get((subj_id, session))
            if mat_path is None:
                logger.warning(f"No .mat file found for subject {subj_id} session {session}")
                continue

            # Use subject_session as index (e.g., "001_1")
            index = f"{subj_id}_{session}"
            dirs.append({
                "index": index,
                "path": video_path,
                "mat_path": mat_path,
                "subject": int(subj_id),
                "session": int(session),
            })

        if not dirs:
            raise ValueError(f"{self.dataset_name}: No valid video-GT pairs found!")

        return sorted(dirs, key=lambda x: (x['subject'], x['session']))

    def split_raw_data(self, data_dirs, begin, end):
        """Split data by subject to avoid data leakage."""
        if begin == 0 and end == 1:
            return data_dirs

        # Group by subject
        data_info = {}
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
        """Preprocess a single recording's data."""
        saved_filename = data_dirs[i]['index']
        target_fs = self.config_data.FS

        # Read video frames, downsample from 60fps to target_fs
        frames = self.read_video(data_dirs[i]['path'], target_fs)

        # Read BVP from .mat file, resample to match video frame count
        bvps = self.read_wave(data_dirs[i]['mat_path'], frames.shape[0])

        frames_clips, bvps_clips = self.preprocess(frames, bvps, config_preprocess)
        input_name_list, _ = self.save_multi_process(
            frames_clips, bvps_clips, saved_filename)
        return input_name_list

    # Max dimension for reading high-res OBF videos (1080x1920).
    # Frames are resized to fit within this limit during reading to avoid OOM.
    # Face detection and subsequent crop+resize to 72x72 works fine at this scale.
    READ_MAX_DIM = 480

    @staticmethod
    def read_video(video_file, target_fs=30):
        """Reads an OBF video file, downsamples from 60fps to target_fs.

        OBF videos are 1080x1920 at 60fps. To avoid excessive memory use,
        frames are resized to a smaller intermediate resolution during reading.

        Args:
            video_file: Path to .avi video file.
            target_fs: Target frame rate (default 30).

        Returns:
            frames: numpy array of shape (T, H, W, 3) in RGB format.
        """
        cap = cv2.VideoCapture(video_file)
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        if video_fps <= 0:
            video_fps = OBFLoader.VIDEO_FPS

        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Calculate resize dimensions (maintain aspect ratio, fit within max_dim)
        max_dim = OBFLoader.READ_MAX_DIM
        scale = min(max_dim / orig_w, max_dim / orig_h)
        if scale < 1.0:
            new_w = int(orig_w * scale)
            new_h = int(orig_h * scale)
            do_resize = True
        else:
            new_w, new_h = orig_w, orig_h
            do_resize = False

        # Calculate frame skip ratio for temporal downsampling
        skip_ratio = video_fps / target_fs

        frames = []
        frame_idx = 0
        next_target = 0.0
        success, frame = cap.read()

        while success:
            if frame_idx >= next_target:
                if do_resize:
                    frame = cv2.resize(frame, (new_w, new_h),
                                       interpolation=cv2.INTER_AREA)
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame_rgb)
                next_target += skip_ratio
            frame_idx += 1
            success, frame = cap.read()

        cap.release()
        return np.asarray(frames)

    @staticmethod
    def read_wave(mat_file, target_length):
        """Reads BVP signal from .mat file and resamples to target_length.

        The .mat file contains Biosignal_Cropped with 4 columns at 256 SPS:
        [time, EEG(256Hz), BVP(128Hz duplicated), RSP(32Hz)]

        BVP values are duplicated in pairs (128 SPS within 256 SPS stream),
        so we take every 2nd sample to get unique BVP at 128 SPS, then
        resample to target_length to match the downsampled video frames.

        Args:
            mat_file: Path to .mat file.
            target_length: Number of frames to resample BVP to.

        Returns:
            bvp: numpy array of shape (target_length,).
        """
        mat_data = sio.loadmat(mat_file)
        biosignal = mat_data['Biosignal_Cropped']

        # Column 2 is BVP, duplicated in pairs at 256 SPS
        bvp_256 = biosignal[:, 2]

        # Take every 2nd sample to get unique BVP at 128 SPS
        bvp_128 = bvp_256[::2]

        # Resample to match video frame count
        bvp_resampled = BaseLoader.resample_ppg(bvp_128, target_length)

        return bvp_resampled
