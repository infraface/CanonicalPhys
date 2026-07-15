"""LMDB-based dataset loader for rPPG data.

Reads face-cropped, resized uint8 frames and raw BVP signals from LMDB,
applies transforms (DiffNormalized, etc.) and chunks at load time.
This allows different models to use different chunk lengths from the
same preprocessed data.
"""

import io
import json
import logging
import os

import lmdb
import numpy as np
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class LMDBDataset(Dataset):
    """LMDB-backed rPPG dataset with on-the-fly transforms and chunking.

    LMDB stores per-subject:
        {sid}_frames: uint8 (T, H, W, C) face-cropped resized frames
        {sid}_labels: float64 (T,) raw BVP signal
        {sid}_nframes: str of frame count

    At load time:
        1. Read subject's full data from LMDB
        2. Slice a chunk of CHUNK_LENGTH frames
        3. Apply data transforms (DiffNormalized, Standardized, Raw)
        4. Apply label transforms
        5. Transpose to requested data format (NCDHW, NDCHW)
    """

    def __init__(self, dataset_name, lmdb_path, config_data):
        self.dataset_name = dataset_name
        self.lmdb_path = lmdb_path
        self.data_format = config_data.DATA_FORMAT
        self.config_data = config_data

        chunk_length = config_data.PREPROCESS.CHUNK_LENGTH
        self.chunk_length = chunk_length

        data_types = config_data.PREPROCESS.DATA_TYPE
        if isinstance(data_types, str):
            data_types = [data_types]
        self.data_types = data_types

        self.label_type = config_data.PREPROCESS.LABEL_TYPE

        # Optional landmark and pose loading
        self.landmarks_path = getattr(config_data, 'LANDMARKS_PATH', None)
        self.poses_path = getattr(config_data, 'POSES_PATH', None)
        self.valid_mask_path = getattr(config_data, 'VALID_MASK_PATH', None)
        self.transforms_path = getattr(config_data, 'TRANSFORMS_PATH', None)
        self.homographies_path = getattr(config_data, 'HOMOGRAPHIES_PATH', None)
        self._landmark_cache = {}
        self._pose_cache = {}
        self._valid_cache = {}
        self._transforms_cache = {}
        self._homographies_cache = {}

        # Read metadata from LMDB (open temporarily, then close).
        # Do NOT store self.env here — LMDB environments are not fork-safe
        # and will crash or fail to pickle with DataLoader num_workers > 0.
        # Instead, each worker lazily opens its own env in _get_env().
        self._env = None
        env = lmdb.open(lmdb_path, readonly=True, lock=False,
                        readahead=False, meminit=False)
        with env.begin() as txn:
            subjects_json = txn.get(b"__subjects__")
            nframes_json = txn.get(b"__nframes__")
        env.close()

        if subjects_json is None or nframes_json is None:
            raise RuntimeError(
                f"LMDB at '{lmdb_path}' is missing metadata "
                f"(__subjects__={subjects_json is not None}, "
                f"__nframes__={nframes_json is not None}). "
                f"The LMDB may be empty or corrupted — "
                f"re-run preprocess_lmdb.py to regenerate it.")

        all_subjects = json.loads(subjects_json)
        all_nframes = json.loads(nframes_json)

        # Split subjects by BEGIN/END range
        begin = config_data.BEGIN
        end = config_data.END
        subjects = self._split_subjects(all_subjects, begin, end)

        # Build chunk index: [(subject_id, chunk_start_idx, chunk_id), ...]
        self.chunks = []
        for sid in subjects:
            nf = all_nframes[sid]
            n_chunks = nf // chunk_length
            for c in range(n_chunks):
                self.chunks.append((sid, c * chunk_length, c))

        logger.info(f"LMDBDataset [{dataset_name}]: {len(subjects)} subjects, "
                     f"{len(self.chunks)} chunks (chunk_length={chunk_length})"
                     f"{', landmarks=ON' if self.landmarks_path else ''}"
                     f"{', poses=ON' if self.poses_path else ''}"
                     f"{', valid_mask=ON' if self.valid_mask_path else ''}"
                     f"{', transforms=ON' if self.transforms_path else ''}")

    @staticmethod
    def _split_subjects(subjects, begin, end):
        """Split subject list by fractional range [begin, end)."""
        if begin == 0 and end == 1:
            return subjects
        n = len(subjects)
        start_idx = int(begin * n)
        end_idx = int(end * n)
        return subjects[start_idx:end_idx]

    def __len__(self):
        return len(self.chunks)

    def _get_env(self):
        """Lazily open LMDB environment (fork-safe for DataLoader workers)."""
        if self._env is None:
            self._env = lmdb.open(self.lmdb_path, readonly=True, lock=False,
                                  readahead=False, meminit=False)
        return self._env

    def _read_subject(self, sid):
        """Read a subject's data from LMDB. Returns (frames_uint8, labels)."""
        env = self._get_env()
        with env.begin(buffers=True) as txn:
            frames_buf = txn.get(f"{sid}_frames".encode())
            labels_buf = txn.get(f"{sid}_labels".encode())

        frames = np.load(io.BytesIO(bytes(frames_buf)))
        labels = np.load(io.BytesIO(bytes(labels_buf)))
        return frames, labels

    def _load_landmarks(self, sid):
        """Load landmark .npy for a subject (cached)."""
        if sid not in self._landmark_cache:
            path = os.path.join(self.landmarks_path, f"{sid}.npy")
            self._landmark_cache[sid] = np.load(path)  # (T, 68, 2) int16
        return self._landmark_cache[sid]

    def _load_poses(self, sid):
        """Load pose .npy for a subject (cached)."""
        if sid not in self._pose_cache:
            path = os.path.join(self.poses_path, f"{sid}.npy")
            self._pose_cache[sid] = np.load(path)  # (T, 3) float32
        return self._pose_cache[sid]

    def _load_valid_mask(self, sid):
        """Load valid_mask .npy for a subject (cached)."""
        if sid not in self._valid_cache:
            path = os.path.join(self.valid_mask_path, f"{sid}.npy")
            self._valid_cache[sid] = np.load(path)  # (T,) bool
        return self._valid_cache[sid]

    def _load_transforms(self, sid):
        """Load transforms .npy for a subject (cached)."""
        if sid not in self._transforms_cache:
            path = os.path.join(self.transforms_path, f"{sid}.npy")
            self._transforms_cache[sid] = np.load(path)  # (T, 4, 4) float32
        return self._transforms_cache[sid]

    def _load_homographies(self, sid):
        """Load precomputed homographies .npy for a subject (cached)."""
        if sid not in self._homographies_cache:
            path = os.path.join(self.homographies_path, f"{sid}.npy")
            self._homographies_cache[sid] = np.load(path)  # (T, 3, 3) float32
        return self._homographies_cache[sid]

    def __getitem__(self, index):
        sid, start, chunk_id = self.chunks[index]
        cl = self.chunk_length

        frames, labels = self._read_subject(sid)

        # Slice chunk
        frames_chunk = frames[start:start + cl].copy()
        labels_chunk = labels[start:start + cl].copy()

        # Apply data transforms
        data = self._apply_data_transforms(frames_chunk)
        labels_out = self._apply_label_transform(labels_chunk)

        # Transpose to requested format
        # data is currently (T, H, W, C)
        if self.data_format == 'NCDHW':
            data = np.transpose(data, (3, 0, 1, 2))   # (C, T, H, W)
        elif self.data_format == 'NDCHW':
            data = np.transpose(data, (0, 3, 1, 2))   # (T, C, H, W)
        elif self.data_format == 'NDHWC':
            pass  # already (T, H, W, C)
        else:
            raise ValueError(f"Unsupported data format: {self.data_format}")

        data = np.float32(data)
        labels_out = np.float32(labels_out)

        result = [data, labels_out, str(sid), str(chunk_id)]

        # Optionally load landmarks (normalized to [0, 1])
        if self.landmarks_path:
            lm = self._load_landmarks(sid)
            lm_chunk = lm[start:start + cl].astype(np.float32) / 71.0
            result.append(lm_chunk)

        # Optionally load poses
        if self.poses_path:
            poses = self._load_poses(sid)
            poses_chunk = poses[start:start + cl].astype(np.float32)
            result.append(poses_chunk)

        # Optionally load valid_mask
        if self.valid_mask_path:
            vm = self._load_valid_mask(sid)
            vm_chunk = vm[start:start + cl].astype(np.float32)
            result.append(vm_chunk)

        # Optionally load transforms
        if self.transforms_path:
            tf = self._load_transforms(sid)
            tf_chunk = tf[start:start + cl].astype(np.float32)
            result.append(tf_chunk)

        # Optionally load precomputed homographies
        if self.homographies_path:
            hom = self._load_homographies(sid)
            hom_chunk = hom[start:start + cl].astype(np.float32)
            result.append(hom_chunk)

        return tuple(result)

    def _apply_data_transforms(self, frames):
        """Apply configured data transforms. frames: (T, H, W, C) uint8."""
        results = []
        for dtype in self.data_types:
            fc = frames.copy().astype(np.float32)
            if dtype == "Raw":
                results.append(fc)
            elif dtype == "DiffNormalized":
                results.append(self._diff_normalize_data(fc))
            elif dtype == "Standardized":
                results.append(self._standardized_data(fc))
            else:
                raise ValueError(f"Unsupported data type: {dtype}")
        return np.concatenate(results, axis=-1)

    def _apply_label_transform(self, labels):
        """Apply configured label transform. labels: (T,) float."""
        labels = labels.astype(np.float64)
        if self.label_type == "Raw":
            return labels
        elif self.label_type == "DiffNormalized":
            return self._diff_normalize_label(labels)
        elif self.label_type == "Standardized":
            return self._standardized_label(labels)
        else:
            raise ValueError(f"Unsupported label type: {self.label_type}")

    @staticmethod
    def _diff_normalize_data(data):
        """DiffNormalized transform on (T, H, W, C) float32 data."""
        n, h, w, c = data.shape
        diff_len = n - 1
        diff_data = np.zeros((diff_len, h, w, c), dtype=np.float32)
        for j in range(diff_len):
            diff_data[j] = (data[j + 1] - data[j]) / (
                data[j + 1] + data[j] + 1e-7)
        std = np.std(diff_data)
        if std > 0:
            diff_data = diff_data / std
        padding = np.zeros((1, h, w, c), dtype=np.float32)
        diff_data = np.append(diff_data, padding, axis=0)
        diff_data[np.isnan(diff_data)] = 0
        return diff_data

    @staticmethod
    def _diff_normalize_label(label):
        """DiffNormalized transform on (T,) label."""
        diff = np.diff(label)
        std = np.std(diff)
        if std > 0:
            diff = diff / std
        diff = np.append(diff, 0.0)
        diff[np.isnan(diff)] = 0
        return diff

    @staticmethod
    def _standardized_data(data):
        """Z-score standardization for (T, H, W, C) data."""
        data = data - np.mean(data)
        std = np.std(data)
        if std > 0:
            data = data / std
        data[np.isnan(data)] = 0
        return data

    @staticmethod
    def _standardized_label(label):
        """Z-score standardization for (T,) label."""
        label = label - np.mean(label)
        std = np.std(label)
        if std > 0:
            label = label / std
        label[np.isnan(label)] = 0
        return label
