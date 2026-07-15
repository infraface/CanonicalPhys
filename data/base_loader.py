"""Base data loader for rPPG datasets.

Provides preprocessing (face crop, resize, DiffNormalized transform, chunking)
and a pytorch Dataset interface that loads preprocessed .npy clips.
"""

import csv
import glob
import logging
import os
import re
import sys
from math import ceil

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

logger = logging.getLogger(__name__)


class BaseLoader(Dataset):
    """Base class for rPPG data loading.

    Handles reading raw data, preprocessing (face crop, resize, transform, chunk),
    saving preprocessed .npy files, and loading them for training.
    """

    def __init__(self, dataset_name, raw_data_path, config_data):
        self.inputs = list()
        self.labels = list()
        self.dataset_name = dataset_name
        self.raw_data_path = raw_data_path
        self.cached_path = config_data.CACHED_PATH
        self.file_list_path = config_data.FILE_LIST_PATH
        self.preprocessed_data_len = 0
        self.data_format = config_data.DATA_FORMAT
        self.do_preprocess = config_data.DO_PREPROCESS
        self.config_data = config_data

        assert (config_data.BEGIN < config_data.END)
        assert (config_data.BEGIN >= 0)
        assert (config_data.END <= 1)

        if config_data.DO_PREPROCESS:
            self.raw_data_dirs = self.get_raw_data(self.raw_data_path)
            self.preprocess_dataset(self.raw_data_dirs, config_data.PREPROCESS,
                                    config_data.BEGIN, config_data.END)
        else:
            if not os.path.exists(self.cached_path):
                raise ValueError(
                    f'{self.dataset_name}: Please set DO_PREPROCESS to True. '
                    f'Preprocessed directory does not exist: {self.cached_path}')
            if not os.path.exists(self.file_list_path):
                logger.info('File list does not exist... generating now...')
                self.raw_data_dirs = self.get_raw_data(self.raw_data_path)
                self.build_file_list_retroactive(self.raw_data_dirs,
                                                 config_data.BEGIN, config_data.END)
                logger.info('File list generated.')
            self.load_preprocessed_data()

        logger.info(f'Cached Data Path: {self.cached_path}')
        logger.info(f'File List Path: {self.file_list_path}')
        logger.info(f'{self.dataset_name} Preprocessed Dataset Length: {self.preprocessed_data_len}')

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        """Returns a clip of video (C,T,H,W) and its corresponding signal (T)."""
        data = np.load(self.inputs[index])
        label = np.load(self.labels[index])
        if self.data_format == 'NDCHW':
            data = np.transpose(data, (0, 3, 1, 2))
        elif self.data_format == 'NCDHW':
            data = np.transpose(data, (3, 0, 1, 2))
        elif self.data_format == 'NDHWC':
            pass
        else:
            raise ValueError('Unsupported Data Format!')
        data = np.float32(data)
        label = np.float32(label)
        item_path = self.inputs[index]
        item_path_filename = item_path.split(os.sep)[-1]
        split_idx = item_path_filename.rindex('_')
        filename = item_path_filename[:split_idx]
        chunk_id = item_path_filename[split_idx + 6:].split('.')[0]
        return data, label, filename, chunk_id

    def get_raw_data(self, raw_data_path):
        raise NotImplementedError("'get_raw_data' Not Implemented")

    def split_raw_data(self, data_dirs, begin, end):
        raise NotImplementedError("'split_raw_data' Not Implemented")

    def preprocess_dataset(self, data_dirs, config_preprocess, begin, end):
        """Preprocess all raw data based on split."""
        data_dirs_split = self.split_raw_data(data_dirs, begin, end)
        logger.info('Preprocessing dataset...')
        file_list = []
        for i in tqdm(range(len(data_dirs_split)), ncols=80,
                      disable=not sys.stdout.isatty()):
            input_name_list = self.preprocess_dataset_subprocess(
                data_dirs_split, config_preprocess, i)
            file_list.extend(input_name_list)
        self.build_file_list_from_list(file_list)
        self.load_preprocessed_data()
        logger.info(f"Total Number of raw files preprocessed: {len(data_dirs_split)}")

    def preprocess_dataset_subprocess(self, data_dirs, config_preprocess, i):
        raise NotImplementedError

    def preprocess(self, frames, bvps, config_preprocess):
        """Preprocess a pair of video frames and PPG labels."""
        frames = self.crop_face_resize(
            frames,
            config_preprocess.CROP_FACE.DO_CROP_FACE,
            config_preprocess.CROP_FACE.BACKEND,
            config_preprocess.CROP_FACE.USE_LARGE_FACE_BOX,
            config_preprocess.CROP_FACE.LARGE_BOX_COEF,
            config_preprocess.CROP_FACE.DETECTION.DO_DYNAMIC_DETECTION,
            config_preprocess.CROP_FACE.DETECTION.DYNAMIC_DETECTION_FREQUENCY,
            config_preprocess.CROP_FACE.DETECTION.USE_MEDIAN_FACE_BOX,
            config_preprocess.RESIZE.W,
            config_preprocess.RESIZE.H)
        data = list()
        for data_type in config_preprocess.DATA_TYPE:
            f_c = frames.copy()
            if data_type == "Raw":
                data.append(f_c)
            elif data_type == "DiffNormalized":
                data.append(BaseLoader.diff_normalize_data(f_c))
            elif data_type == "Standardized":
                data.append(BaseLoader.standardized_data(f_c))
            else:
                raise ValueError("Unsupported data type!")
        data = np.concatenate(data, axis=-1)

        if config_preprocess.LABEL_TYPE == "Raw":
            pass
        elif config_preprocess.LABEL_TYPE == "DiffNormalized":
            bvps = BaseLoader.diff_normalize_label(bvps)
        elif config_preprocess.LABEL_TYPE == "Standardized":
            bvps = BaseLoader.standardized_label(bvps)
        else:
            raise ValueError("Unsupported label type!")

        if config_preprocess.DO_CHUNK:
            frames_clips, bvps_clips = self.chunk(
                data, bvps, config_preprocess.CHUNK_LENGTH)
        else:
            frames_clips = np.array([data])
            bvps_clips = np.array([bvps])

        return frames_clips, bvps_clips

    def _get_retinaface_detector(self):
        """Lazily initialize RetinaFace detector (created once, reused across frames)."""
        if not hasattr(self, '_retinaface_detector') or self._retinaface_detector is None:
            from utils.retinaface import FaceDetector
            model_path = self.config_data.PREPROCESS.CROP_FACE.RETINAFACE_MODEL_PATH
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            self._retinaface_detector = FaceDetector(
                model_path=model_path,
                network='resnet50',
                device=device
            )
        return self._retinaface_detector

    def face_detection(self, frame, backend, use_larger_box=False, larger_box_coef=1.0):
        """Face detection on a single frame.

        Supports backends:
            'HC': Haar Cascade (OpenCV, fast but less accurate)
            'RF': RetinaFace (deep learning, more robust)

        Returns:
            face_box_coor: [x, y, w, h] face bounding box coordinates.
        """
        if backend == "HC":
            detector = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            face_zone = detector.detectMultiScale(frame[:, :, :3].astype(np.uint8))
            if len(face_zone) < 1:
                logger.warning("No Face Detected")
                face_box_coor = [0, 0, frame.shape[1], frame.shape[0]]
            elif len(face_zone) >= 2:
                max_width_index = np.argmax(face_zone[:, 2])
                face_box_coor = face_zone[max_width_index]
                logger.warning("More than one face detected. Cropping the largest.")
            else:
                face_box_coor = face_zone[0]
        elif backend == "RF":
            rf_detector = self._get_retinaface_detector()
            # RetinaFace expects BGR input; frames are stored in RGB
            frame_bgr = cv2.cvtColor(frame[:, :, :3].astype(np.uint8), cv2.COLOR_RGB2BGR)
            detections = rf_detector.detect(frame_bgr)
            if not detections:
                logger.warning("No Face Detected")
                face_box_coor = [0, 0, frame.shape[1], frame.shape[0]]
            else:
                # Take the detection with highest confidence
                best = max(detections, key=lambda d: d.confidence)
                x1, y1, x2, y2 = best.bbox
                # Convert [x1, y1, x2, y2] to [x, y, w, h]
                face_box_coor = np.array([int(x1), int(y1), int(x2 - x1), int(y2 - y1)])
        else:
            raise ValueError(f"Unsupported face detection backend: {backend}")

        if use_larger_box:
            face_box_coor[0] = max(0, face_box_coor[0] - (larger_box_coef - 1.0) / 2 * face_box_coor[2])
            face_box_coor[1] = max(0, face_box_coor[1] - (larger_box_coef - 1.0) / 2 * face_box_coor[3])
            face_box_coor[2] = larger_box_coef * face_box_coor[2]
            face_box_coor[3] = larger_box_coef * face_box_coor[3]
        return face_box_coor

    def crop_face_resize(self, frames, use_face_detection, backend, use_larger_box,
                         larger_box_coef, use_dynamic_detection, detection_freq,
                         use_median_box, width, height):
        """Crop face and resize frames."""
        if use_dynamic_detection:
            num_dynamic_det = ceil(frames.shape[0] / detection_freq)
        else:
            num_dynamic_det = 1

        face_region_all = []
        for idx in range(num_dynamic_det):
            if use_face_detection:
                face_region_all.append(
                    self.face_detection(frames[detection_freq * idx], backend,
                                        use_larger_box, larger_box_coef))
            else:
                face_region_all.append([0, 0, frames.shape[1], frames.shape[2]])
        face_region_all = np.asarray(face_region_all, dtype='int')

        if use_median_box:
            face_region_median = np.median(face_region_all, axis=0).astype('int')

        total_frames, _, _, channels = frames.shape
        resized_frames = np.zeros((total_frames, height, width, channels))
        for i in range(total_frames):
            frame = frames[i]
            if use_dynamic_detection:
                reference_index = i // detection_freq
            else:
                reference_index = 0
            if use_face_detection:
                if use_median_box:
                    face_region = face_region_median
                else:
                    face_region = face_region_all[reference_index]
                frame = frame[max(face_region[1], 0):min(face_region[1] + face_region[3], frame.shape[0]),
                              max(face_region[0], 0):min(face_region[0] + face_region[2], frame.shape[1])]
            resized_frames[i] = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        return resized_frames

    def chunk(self, frames, bvps, chunk_length):
        """Chunk data into non-overlapping clips of chunk_length frames."""
        clip_num = frames.shape[0] // chunk_length
        frames_clips = [frames[i * chunk_length:(i + 1) * chunk_length] for i in range(clip_num)]
        bvps_clips = [bvps[i * chunk_length:(i + 1) * chunk_length] for i in range(clip_num)]
        return np.array(frames_clips), np.array(bvps_clips)

    def save_multi_process(self, frames_clips, bvps_clips, filename):
        """Save all chunked data as .npy files."""
        if not os.path.exists(self.cached_path):
            os.makedirs(self.cached_path, exist_ok=True)
        count = 0
        input_path_name_list = []
        label_path_name_list = []
        for i in range(len(bvps_clips)):
            input_path_name = os.path.join(
                self.cached_path, f"{filename}_input{count}.npy")
            label_path_name = os.path.join(
                self.cached_path, f"{filename}_label{count}.npy")
            input_path_name_list.append(input_path_name)
            label_path_name_list.append(label_path_name)
            np.save(input_path_name, frames_clips[i])
            np.save(label_path_name, bvps_clips[i])
            count += 1
        return input_path_name_list, label_path_name_list

    def build_file_list_from_list(self, file_list):
        """Build and save a file list CSV from a list of input paths."""
        if not file_list:
            raise ValueError(f'{self.dataset_name}: No files in file list')
        file_list_df = pd.DataFrame(file_list, columns=['input_files'])
        os.makedirs(os.path.dirname(self.file_list_path), exist_ok=True)
        file_list_df.to_csv(self.file_list_path)

    def build_file_list_retroactive(self, data_dirs, begin, end):
        """Build file list retroactively from existing preprocessed data."""
        data_dirs_subset = self.split_raw_data(data_dirs, begin, end)
        filename_list = []
        for i in range(len(data_dirs_subset)):
            filename_list.append(data_dirs_subset[i]['index'])
        filename_list = list(set(filename_list))
        file_list = []
        for fname in filename_list:
            processed_file_data = list(
                glob.glob(os.path.join(self.cached_path, f"{fname}_input*.npy")))
            file_list += processed_file_data
        if not file_list:
            raise ValueError(
                f'{self.dataset_name}: File list empty. '
                'Check preprocessed data folder exists and is not empty.')
        file_list_df = pd.DataFrame(file_list, columns=['input_files'])
        os.makedirs(os.path.dirname(self.file_list_path), exist_ok=True)
        file_list_df.to_csv(self.file_list_path)

    def load_preprocessed_data(self):
        """Load the preprocessed data listed in the file list."""
        file_list_df = pd.read_csv(self.file_list_path)
        inputs = file_list_df['input_files'].tolist()
        if not inputs:
            raise ValueError(f'{self.dataset_name} dataset loading data error!')
        inputs = sorted(inputs)
        labels = [input_file.replace("input", "label") for input_file in inputs]
        self.inputs = inputs
        self.labels = labels
        self.preprocessed_data_len = len(inputs)

    @staticmethod
    def diff_normalize_data(data):
        """Calculate discrete difference in video data along time-axis and normalize by std."""
        n, h, w, c = data.shape
        diffnormalized_len = n - 1
        diffnormalized_data = np.zeros((diffnormalized_len, h, w, c), dtype=np.float32)
        diffnormalized_data_padding = np.zeros((1, h, w, c), dtype=np.float32)
        for j in range(diffnormalized_len):
            diffnormalized_data[j, :, :, :] = (data[j + 1, :, :, :] - data[j, :, :, :]) / (
                    data[j + 1, :, :, :] + data[j, :, :, :] + 1e-7)
        diffnormalized_data = diffnormalized_data / np.std(diffnormalized_data)
        diffnormalized_data = np.append(diffnormalized_data, diffnormalized_data_padding, axis=0)
        diffnormalized_data[np.isnan(diffnormalized_data)] = 0
        return diffnormalized_data

    @staticmethod
    def diff_normalize_label(label):
        """Calculate discrete difference in labels along time-axis and normalize by std."""
        diff_label = np.diff(label, axis=0)
        diffnormalized_label = diff_label / np.std(diff_label)
        diffnormalized_label = np.append(diffnormalized_label, np.zeros(1), axis=0)
        diffnormalized_label[np.isnan(diffnormalized_label)] = 0
        return diffnormalized_label

    @staticmethod
    def standardized_data(data):
        """Z-score standardization for video data."""
        data = data - np.mean(data)
        data = data / np.std(data)
        data[np.isnan(data)] = 0
        return data

    @staticmethod
    def standardized_label(label):
        """Z-score standardization for label signal."""
        label = label - np.mean(label)
        label = label / np.std(label)
        label[np.isnan(label)] = 0
        return label

    @staticmethod
    def resample_ppg(input_signal, target_length):
        """Resample a PPG signal to a target length."""
        return np.interp(
            np.linspace(1, input_signal.shape[0], target_length),
            np.linspace(1, input_signal.shape[0], input_signal.shape[0]),
            input_signal)
