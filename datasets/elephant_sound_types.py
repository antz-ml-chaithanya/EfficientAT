import os
from torch.utils.data import Dataset as TorchDataset
import torch
import numpy as np
import librosa
import glob

from datasets.helpers.audiodatasets import PreprocessDataset, get_roll_func

# specify elephant sounds location in 'dataset_dir'
# Directory structure should be:
# dataset_dir/
#   - Ganga_Chirp/
#   - Ganga_squeak/
#   - ganga_trumpet/
#   - (other sound type folders)

dataset_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "ganga_dataset")

# Sound type classes based on folder names
SOUND_TYPES = ['chirp', 'squeak', 'trumpet', 'rumble']


def pad_or_truncate(x, audio_length):
    """Pad all audio to specific length."""
    if len(x) <= audio_length:
        return np.concatenate((x, np.zeros(audio_length - len(x), dtype=np.float32)), axis=0)
    else:
        return x[0: audio_length]


def pydub_augment(waveform, gain_augment=0):
    if gain_augment:
        gain = torch.randint(gain_augment * 2, (1,)).item() - gain_augment
        amp = 10 ** (gain / 20)
        waveform = waveform * amp
    return waveform


class MixupDataset(TorchDataset):
    """ Mixing Up wave forms
    """

    def __init__(self, dataset, beta=2, rate=0.5):
        self.beta = beta
        self.rate = rate
        self.dataset = dataset
        print(f"Mixing up waveforms from dataset of len {len(dataset)}")

    def __getitem__(self, index):
        if torch.rand(1) < self.rate:
            x1, f1, y1 = self.dataset[index]
            idx2 = torch.randint(len(self.dataset), (1,)).item()
            x2, f2, y2 = self.dataset[idx2]
            l = np.random.beta(self.beta, self.beta)
            l = max(l, 1. - l)
            x1 = x1 - x1.mean()
            x2 = x2 - x2.mean()
            x = (x1 * l + x2 * (1. - l))
            x = x - x.mean()
            return x, f1, (y1 * l + y2 * (1. - l))
        return self.dataset[index]

    def __len__(self):
        return len(self.dataset)


class ElephantSoundTypeDataset(TorchDataset):
    def __init__(self, dataset_dir, train=True, resample_rate=32000, classes_num=None,
                 clip_length=5, gain_augment=0, train_split=0.8):
        """
        Reads audio files from folders organized by sound type.
        Each folder name should contain the sound type (chirp, squeak, trumpet, rumble).
        """
        self.resample_rate = resample_rate
        self.clip_length = clip_length * resample_rate
        self.gain_augment = gain_augment
        self.dataset_dir = dataset_dir
        
        # Collect all audio files with their sound types
        self.audio_files = []
        self.sound_types = []
        
        # Find all subdirectories
        if not os.path.exists(dataset_dir):
            raise ValueError(f"Dataset directory does not exist: {dataset_dir}")
        
        for subdir in os.listdir(dataset_dir):
            subdir_path = os.path.join(dataset_dir, subdir)
            if not os.path.isdir(subdir_path):
                continue
            
            # Determine sound type from folder name (case-insensitive)
            sound_type = None
            subdir_lower = subdir.lower()
            for st in SOUND_TYPES:
                if st in subdir_lower:
                    sound_type = st
                    break
            
            if sound_type is None:
                print(f"Warning: Could not determine sound type for folder: {subdir}")
                continue
            
            # Find all wav files in this subdirectory
            wav_files = glob.glob(os.path.join(subdir_path, "*.wav"))
            for wav_file in wav_files:
                self.audio_files.append(wav_file)
                self.sound_types.append(sound_type)
        
        if len(self.audio_files) == 0:
            raise ValueError(f"No audio files found in {dataset_dir}")
        
        # Determine unique sound types found and create mapping
        unique_sound_types = sorted(list(set(self.sound_types)))
        self.sound_type_to_class = {st: idx for idx, st in enumerate(unique_sound_types)}
        
        # Use provided classes_num or infer from data
        if classes_num is None:
            classes_num = len(unique_sound_types)
        self.classes_num = classes_num
        
        if classes_num < len(unique_sound_types):
            raise ValueError(f"Provided classes_num ({classes_num}) is less than number of unique sound types ({len(unique_sound_types)})")
        
        # Convert sound types to class indices
        self.labels = [self.sound_type_to_class[st] for st in self.sound_types]
        
        # Split into train/test
        indices = np.arange(len(self.audio_files))
        np.random.seed(42)  # For reproducibility
        np.random.shuffle(indices)
        split_idx = int(len(indices) * train_split)
        
        if train:
            self.indices = indices[:split_idx]
        else:
            self.indices = indices[split_idx:]
        
        print(f"Elephant Sound Type Dataset ({'train' if train else 'test'}):")
        print(f"  Total files: {len(self.audio_files)}")
        print(f"  Split: {len(self.indices)} files")
        print(f"  Sound types found: {unique_sound_types}")
        print(f"  Classes: {self.classes_num}")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        """Load waveform and target of an audio clip.
        Returns:
          waveform: (1, clip_samples)
          filename: str
          target: (classes_num,) one-hot encoded
        """
        actual_idx = self.indices[index]
        audio_path = self.audio_files[actual_idx]
        label = self.labels[actual_idx]
        
        waveform, _ = librosa.load(audio_path, sr=self.resample_rate, mono=True)
        if self.gain_augment:
            waveform = pydub_augment(torch.from_numpy(waveform), self.gain_augment).numpy()
        waveform = pad_or_truncate(waveform, self.clip_length)
        target = np.zeros(self.classes_num)
        target[label] = 1
        
        filename = os.path.basename(audio_path)
        return waveform.reshape(1, -1), filename, target


def get_base_training_set(resample_rate=32000, gain_augment=0, train_split=0.8, classes_num=None):
    ds = ElephantSoundTypeDataset(dataset_dir, train=True,
                                   resample_rate=resample_rate, gain_augment=gain_augment,
                                   train_split=train_split, classes_num=classes_num)
    return ds


def get_base_test_set(resample_rate=32000, train_split=0.8, classes_num=None):
    ds = ElephantSoundTypeDataset(dataset_dir, train=False, resample_rate=resample_rate,
                                   train_split=train_split, classes_num=classes_num)
    return ds


def get_training_set(resample_rate=32000, roll=False, wavmix=False, gain_augment=0, train_split=0.8, classes_num=None):
    ds = get_base_training_set(resample_rate=resample_rate, gain_augment=gain_augment,
                                train_split=train_split, classes_num=classes_num)
    if roll:
        ds = PreprocessDataset(ds, get_roll_func())
    if wavmix:
        ds = MixupDataset(ds)
    return ds


def get_test_set(resample_rate=32000, train_split=0.8, classes_num=None):
    ds = get_base_test_set(resample_rate, train_split=train_split, classes_num=classes_num)
    return ds

