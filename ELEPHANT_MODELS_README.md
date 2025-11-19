# Elephant Sound Classification Models

This directory contains two models for elephant sound analysis:

1. **Elephant Sound Type Classification** - Classifies elephant sounds into types (chirp, squeak, trumpet, rumble)
2. **Individual Elephant Identification** - Identifies which specific elephant produced the sound

## Dataset Structure

The models expect audio files organized in the following structure:

```
Ganga_26th April morning_Raw/
├── Ganga_Chirp/
│   ├── Ganga_chirping_1.wav
│   ├── Ganga_chirping_2.wav
│   └── ...
├── Ganga_squeak/
│   ├── Ganga_squeaking_1.wav
│   └── ...
├── ganga_trumpet/
│   ├── Ganga_trumpeting_1.wav
│   └── ...
└── (other folders)
```

### For Sound Type Classification:
- Folders should contain sound type keywords: `chirp`, `squeak`, `trumpet`, or `rumble` (case-insensitive)
- The model will automatically detect which sound types are present

### For Individual Elephant Identification:
- Folders should be named as `ElephantName_SoundType` (e.g., `Ganga_Chirp`, `Elephant2_squeak`)
- The model extracts the elephant name from the part before the underscore

## Training Models

### 1. Train Sound Type Classification Model

This model classifies elephant sounds into types (chirp, squeak, trumpet, rumble).

```bash
python ex_elephant_sound_types.py --cuda --pretrained --model_name=mn10_as --batch_size=32 --n_epochs=100
```

**Key Arguments:**
- `--pretrained`: Use pre-trained AudioSet model (recommended)
- `--model_name`: Pre-trained model to use (e.g., `mn10_as`, `dymn10_as`)
- `--batch_size`: Batch size (adjust based on GPU memory)
- `--n_epochs`: Number of training epochs
- `--num_classes`: Number of sound type classes (auto-detected if not specified)
- `--train_split`: Train/test split ratio (default: 0.8)

**Example with custom settings:**
```bash
python ex_elephant_sound_types.py \
    --cuda \
    --pretrained \
    --model_name=dymn10_as \
    --batch_size=16 \
    --n_epochs=150 \
    --lr=4e-5 \
    --train_split=0.75
```

### 2. Train Individual Elephant Identification Model

This model identifies which specific elephant produced the sound.

```bash
python ex_elephant_identification.py --cuda --pretrained --model_name=mn10_as --batch_size=32 --n_epochs=100
```

**Key Arguments:**
- `--pretrained`: Use pre-trained AudioSet model (recommended)
- `--model_name`: Pre-trained model to use (e.g., `mn10_as`, `dymn10_as`)
- `--batch_size`: Batch size (adjust based on GPU memory)
- `--n_epochs`: Number of training epochs
- `--num_classes`: Number of elephant classes (auto-detected if not specified)
- `--train_split`: Train/test split ratio (default: 0.8)

**Example with custom settings:**
```bash
python ex_elephant_identification.py \
    --cuda \
    --pretrained \
    --model_name=dymn10_as \
    --batch_size=16 \
    --n_epochs=150 \
    --lr=4e-5 \
    --train_split=0.75
```

## Model Files

Trained models are saved in the `saved_models/` directory:
- Sound type models: `saved_models/elephant_sound_types/elephant_sound_types_epoch_{epoch}_acc_{accuracy}.pt`
- Identification models: `saved_models/elephant_identification/elephant_identification_epoch_{epoch}_acc_{accuracy}.pt`

## Notes

- Both models use the EfficientAT architecture (MobileNet or Dynamic MobileNet)
- Pre-trained models are fine-tuned on your elephant sound data
- Training progress is printed to console (train loss, validation accuracy, validation loss)
- The dataset automatically splits into train/test sets
- Audio augmentation (roll, wavmix) can be enabled/disabled with flags

## Inference

After training, you can use the trained models to classify new audio files.

### Sound Type Classification Inference

```bash
python inference_elephant_sound_types.py \
    --model_path saved_models/elephant_sound_types/elephant_sound_types_epoch_99_acc_950.pt \
    --model_name mn10_as \
    --num_classes 3 \
    --audio_path path/to/audio.wav \
    --cuda
```

**Arguments:**
- `--model_path`: Path to your trained model checkpoint
- `--model_name`: Model architecture (must match training, e.g., `mn10_as`, `dymn10_as`)
- `--num_classes`: Number of sound type classes (must match training)
- `--audio_path`: Path to audio file for inference
- `--cuda`: Use GPU if available

**Example Output:**
```
============================================================
Elephant Sound Type Classification Results
============================================================
Audio file: test_audio.wav

chirp           : 0.8234 (82.34%) <-- PREDICTED
squeak          : 0.1234 (12.34%)
trumpet         : 0.0532 (5.32%)
============================================================
```

### Elephant Identification Inference

```bash
python inference_elephant_identification.py \
    --model_path saved_models/elephant_identification/elephant_identification_epoch_99_acc_920.pt \
    --model_name mn10_as \
    --num_classes 1 \
    --elephant_names "Ganga" \
    --audio_path path/to/audio.wav \
    --cuda
```

**Arguments:**
- `--model_path`: Path to your trained model checkpoint
- `--model_name`: Model architecture (must match training)
- `--num_classes`: Number of elephant classes (must match training)
- `--elephant_names`: Comma-separated list of elephant names in order (e.g., "Ganga,Raja,Shanti")
- `--audio_path`: Path to audio file for inference
- `--cuda`: Use GPU if available

**Example Output:**
```
============================================================
Elephant Identification Results
============================================================
Audio file: test_audio.wav

Ganga               : 0.9123 (91.23%) <-- PREDICTED
============================================================
```

### Using Inference Functions in Python

You can also import and use the inference functions programmatically:

```python
from inference_elephant_sound_types import infer_sound_type
import argparse

# Create args object
args = argparse.Namespace(
    model_path='saved_models/elephant_sound_types/model.pt',
    model_name='mn10_as',
    num_classes=3,
    audio_path='test.wav',
    cuda=True,
    sample_rate=32000,
    window_size=800,
    hop_size=320,
    n_mels=128,
    head_type='mlp'
)

# Run inference
sound_type, confidence = infer_sound_type(args)
print(f"Predicted: {sound_type} with {confidence*100:.2f}% confidence")
```

## Adding More Data

To add more elephant sounds:
1. Create new folders following the naming convention
2. Place `.wav` files in the appropriate folders
3. The models will automatically detect new sound types or elephants

For example, to add a new elephant "Raja":
- Create folders like: `Raja_Chirp/`, `Raja_squeak/`, etc.
- The identification model will automatically include "Raja" as a new class

