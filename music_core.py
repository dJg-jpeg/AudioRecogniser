import os
import pickle
from collections import Counter

import faiss
import librosa
import numpy as np
import scipy.signal
from scipy.signal import savgol_filter, wiener

np.complex = complex  # для сумісності з librosa


def bandpass_filter(y, sr, low=80, high=8000):
    sos = scipy.signal.butter(6, [low, high], btype="bandpass", fs=sr, output="sos")
    return scipy.signal.sosfilt(sos, y)


def normalize_feature_block(block):
    return (block - np.mean(block)) / (np.std(block) + 1e-8)


def enhance_audio(y, sr):
    y = librosa.util.normalize(y)
    y, _ = librosa.effects.trim(y)
    y = bandpass_filter(y, sr)
    y = wiener(y)
    y = savgol_filter(y, 9, 2)
    energy = librosa.feature.rms(y=y)[0]
    frames = np.nonzero(energy > np.percentile(energy, 25))[0]
    if frames.size:
        y = y[frames[0] * 512 : frames[-1] * 512]
    return y


def extract_robust_features(y, sr):
    cqt = librosa.amplitude_to_db(
        np.abs(librosa.cqt(y=y, sr=sr, n_bins=60, bins_per_octave=12))
    )
    cqt_mean = normalize_feature_block(np.mean(cqt, axis=1))

    chroma_cqt = librosa.feature.chroma_cqt(y=y, sr=sr)
    chroma_mean = normalize_feature_block(np.mean(chroma_cqt, axis=1))
    chroma_std = normalize_feature_block(np.std(chroma_cqt, axis=1))

    contrast = normalize_feature_block(
        np.mean(librosa.feature.spectral_contrast(y=y, sr=sr), axis=1)
    )
    rolloff = normalize_feature_block(
        np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr), axis=1)
    )
    zcr = normalize_feature_block(
        np.mean(librosa.feature.zero_crossing_rate(y), axis=1)
    )

    tempogram = librosa.feature.tempogram(y=y, sr=sr)
    tempo_features = normalize_feature_block(np.mean(tempogram, axis=1))

    combined = np.concatenate(
        [cqt_mean, chroma_mean, chroma_std, contrast, rolloff, zcr, tempo_features]
    )
    return combined.astype("float32")


def l2_normalize(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-8
    return vectors / norms


class MusicRecognizerCore:
    def __init__(
        self,
        tracks_dir="tracks",
        index_file="faiss_index.bin",
        meta_file="faiss_meta.pkl",
    ):
        self.tracks_dir = tracks_dir
        self.index_file = index_file
        self.meta_file = meta_file
        self.feature_dim = None
        self.track_names = []
        self.features = None
        self.index = None
        self.database = self.load_database()
        self.load_or_build_index()

    def load_database(self):
        if not os.path.exists(self.tracks_dir):
            os.makedirs(self.tracks_dir)
        return {
            os.path.splitext(f)[0]: os.path.join(self.tracks_dir, f)
            for f in os.listdir(self.tracks_dir)
            if f.lower().endswith((".wav", ".mp3", ".flac"))
        }

    @staticmethod
    def extract_features(y, sr, enhance=True):
        if enhance:
            y = enhance_audio(y, sr)
        return extract_robust_features(y, sr)

    def extract_track_feature_blocks(self, y, sr, enhance=True):
        if enhance:
            y = enhance_audio(y, sr)
        duration_sec = len(y) / sr
        window_sec = min(15.0, max(3.0, duration_sec * 0.6))
        hop_sec = window_sec * 0.5
        n_samples_window = int(sr * window_sec)
        n_samples_hop = int(sr * hop_sec)
        feats = []
        seen = set()
        for start in range(0, max(len(y) - n_samples_window + 1, 1), n_samples_hop):
            y_win = y[start : start + n_samples_window]
            feat = self.extract_features(y_win, sr)
            key = tuple(np.round(feat, 4))
            if key not in seen:
                seen.add(key)
                feats.append(feat)
        return feats

    def extract_features_for_tracks(self, track_dict, enhance=True):
        feats, names = [], []
        for name, path in track_dict.items():
            y, sr = librosa.load(path, sr=22050, mono=True)
            blocks = self.extract_track_feature_blocks(y, sr, enhance=enhance)
            for feat in blocks:
                feats.append(feat)
                names.append(name)
        return np.vstack(feats).astype("float32"), names

    def build_index(self):
        feats, names = self.extract_features_for_tracks(self.database, enhance=True)
        self.features = l2_normalize(feats)
        self.feature_dim = self.features.shape[1]
        self.index = faiss.IndexFlatL2(self.feature_dim)
        self.index.add(self.features)
        self.track_names = names
        self.save_index()

    def save_index(self):
        faiss.write_index(self.index, self.index_file)
        with open(self.meta_file, "wb") as f:
            pickle.dump(
                {
                    "track_names": self.track_names,
                    "features": self.features,
                },
                f,
            )

    def load_or_build_index(self):
        if os.path.exists(self.index_file) and os.path.exists(self.meta_file):
            try:
                self.index = faiss.read_index(self.index_file)
                with open(self.meta_file, "rb") as f:
                    meta = pickle.load(f)
                self.track_names = meta["track_names"]
                self.features = meta["features"]
                self.feature_dim = self.features.shape[1]
            except Exception:
                self.build_index()
        else:
            self.build_index()

    def add_track_to_index(self, file_path, track_name=None):
        if track_name is None:
            track_name = os.path.splitext(os.path.basename(file_path))[0]

        if track_name in self.track_names:
            return False

        feats, names = self.extract_features_for_tracks(
            {track_name: file_path}, enhance=True
        )
        feats = l2_normalize(feats)

        if self.index is None:
            self.feature_dim = feats.shape[1]
            self.index = faiss.IndexFlatL2(self.feature_dim)
            self.features = feats
        else:
            if feats.shape[1] != self.feature_dim:
                raise ValueError("Розмірність фічів не збігається з індексом")
            self.index.add(feats)
            self.features = np.vstack([self.features, feats])

        self.track_names += names
        self.database[track_name] = file_path
        self.save_index()
        return True

    def remove_track_from_index(self, track_name):
        if track_name not in self.database:
            return False

        # Видалити фічі, пов'язані з цим треком
        indices_to_keep = [
            i for i, name in enumerate(self.track_names) if name != track_name
        ]
        self.features = self.features[indices_to_keep]
        self.track_names = [self.track_names[i] for i in indices_to_keep]

        # Перебудувати індекс
        if self.features.size == 0:
            self.index = None
            self.feature_dim = None
        else:
            self.feature_dim = self.features.shape[1]
            self.index = faiss.IndexFlatL2(self.feature_dim)
            self.index.add(self.features)

        # Видалити з бази і з диску
        track_path = self.database.pop(track_name)
        if os.path.exists(track_path):
            os.remove(track_path)

        self.save_index()
        return True

    def recognize_file(self, file_path):
        y, sr = librosa.load(file_path, sr=22050, mono=True)
        y = enhance_audio(y, sr)
        duration_sec = len(y) / sr
        window_sec = min(15.0, max(3.0, duration_sec * 0.6))
        hop_sec = window_sec * 0.5
        n_samples_window = int(sr * window_sec)
        n_samples_hop = int(sr * hop_sec)
        candidates = []
        distances = []
        time_slots = []
        for i, start in enumerate(
            range(0, max(len(y) - n_samples_window + 1, 1), n_samples_hop)
        ):
            y_win = y[start : start + n_samples_window]
            feat = l2_normalize(
                self.extract_features(y_win, sr, enhance=False).reshape(1, -1)
            )
            D, I = self.index.search(feat, k=3)
            for dist, idx in zip(D[0], I[0]):
                candidates.append(self.track_names[idx])
                distances.append(dist)
                time_slots.append(i)
        if not candidates:
            return [], {}
        counter = Counter(candidates)
        avg_d = {
            name: np.mean([d for c, d in zip(candidates, distances) if c == name])
            for name in counter
        }
        time_variance = {
            name: np.var([t for c, t in zip(candidates, time_slots) if c == name])
            for name in counter
        }
        combined = {
            name: (counter[name] / (avg_d[name] + 1e-8))
            * (1.0 / (1 + time_variance[name]))
            for name in counter
        }
        best = max(combined.items(), key=lambda x: x[1])
        if avg_d[best[0]] > 0.35:
            return [], avg_d
        return [best], avg_d
