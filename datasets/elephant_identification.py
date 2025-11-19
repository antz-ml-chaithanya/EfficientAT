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
#   - ElephantName1_soundtype/
#   - ElephantName2_soundtype/
#   - (etc.)

dataset_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "ganga_dataset")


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


class ElephantIdentificationDataset(TorchDataset):
    def __init__(self, dataset_dir, train=True, resample_rate=32000, classes_num=None,
                 clip_length=5, gain_augment=0, train_split=0.8):
        """
        Reads audio files and identifies which elephant produced the sound.
        Elephant name is extracted from folder name (e.g., "Ganga_Chirp" -> "Ganga").
        """
        self.resample_rate = resample_rate
        self.clip_length = clip_length * resample_rate
        self.gain_augment = gain_augment
        self.dataset_dir = dataset_dir
        
        # Collect all audio files with their elephant labels
        self.audio_files = []
        self.elephant_names = []
        
        # Find all subdirectories and extract elephant names
        if not os.path.exists(dataset_dir):
            raise ValueError(f"Dataset directory does not exist: {dataset_dir}")
        
        elephant_name_set = set()
        
        for subdir in os.listdir(dataset_dir):
            subdir_path = os.path.join(dataset_dir, subdir)
            if not os.path.isdir(subdir_path):
                continue
            
            # Extract elephant name from folder name
            # Format: "ElephantName_SoundType" or "elephantname_soundtype"
            # Take the part before the first underscore
            parts = subdir.split('_')
            if len(parts) > 0:
                elephant_name = parts[0].capitalize()  # Normalize to capitalize first letter
                elephant_name_set.add(elephant_name)
                
                # Find all wav files in this subdirectory
                wav_files = glob.glob(os.path.join(subdir_path, "*.wav"))
                for wav_file in wav_files:
                    self.audio_files.append(wav_file)
                    self.elephant_names.append(elephant_name)
        
        if len(self.audio_files) == 0:
            raise ValueError(f"No audio files found in {dataset_dir}")
        
        # Create mapping from elephant name to class index
        unique_elephants = sorted(list(elephant_name_set))
        self.elephant_to_class = {name: idx for idx, name in enumerate(unique_elephants)}
        self.class_to_elephant = {idx: name for name, idx in self.elephant_to_class.items()}
        
        # Use provided classes_num or infer from data
        if classes_num is None:
            classes_num = len(unique_elephants)
        self.classes_num = classes_num
        
        if classes_num < len(unique_elephants):
            raise ValueError(f"Provided classes_num ({classes_num}) is less than number of unique elephants ({len(unique_elephants)})")
        
        # Convert elephant names to class indices
        self.labels = [self.elephant_to_class[name] for name in self.elephant_names]
        
        # Split into train/test
        indices = np.arange(len(self.audio_files))
        np.random.seed(42)  # For reproducibility
        np.random.shuffle(indices)
        split_idx = int(len(indices) * train_split)
        
        if train:
            self.indices = indices[:split_idx]
        else:
            self.indices = indices[split_idx:]
        
        print(f"Elephant Identification Dataset ({'train' if train else 'test'}):")
        print(f"  Total files: {len(self.audio_files)}")
        print(f"  Split: {len(self.indices)} files")
        print(f"  Elephants: {unique_elephants}")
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
    ds = ElephantIdentificationDataset(dataset_dir, train=True,
                                       resample_rate=resample_rate, gain_augment=gain_augment,
                                       train_split=train_split, classes_num=classes_num)
    return ds


def get_base_test_set(resample_rate=32000, train_split=0.8, classes_num=None):
    ds = ElephantIdentificationDataset(dataset_dir, train=False, resample_rate=resample_rate,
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

