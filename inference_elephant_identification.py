import argparse
import torch
import librosa
import numpy as np
from torch import autocast
from contextlib import nullcontext
import os

from models.mn.model import get_model as get_mobilenet
from models.dymn.model import get_model as get_dymn
from models.preprocess import AugmentMelSTFT
from helpers.utils import NAME_TO_WIDTH


def pad_or_truncate(x, audio_length):
    """Pad all audio to specific length."""
    if len(x) <= audio_length:
        return np.concatenate((x, np.zeros(audio_length - len(x), dtype=np.float32)), axis=0)
    else:
        return x[0: audio_length]


def infer_elephant_identity(args):
    """
    Run inference on an audio clip to identify which elephant produced the sound.
    """
    device = torch.device('cuda') if args.cuda and torch.cuda.is_available() else torch.device('cpu')
    audio_path = args.audio_path
    model_path = args.model_path
    sample_rate = args.sample_rate
    window_size = args.window_size
    hop_size = args.hop_size
    n_mels = args.n_mels
    num_classes = args.num_classes
    elephant_names = args.elephant_names

    # Parse elephant names if provided as comma-separated string
    if isinstance(elephant_names, str):
        elephant_names = [name.strip() for name in elephant_names.split(',')]
    
    # If not provided, use default or generic names
    if not elephant_names or len(elephant_names) != num_classes:
        elephant_names = [f"Elephant_{i+1}" for i in range(num_classes)]
        print(f"Warning: Using generic elephant names. Provide --elephant_names for actual names.")

    # Load model
    if model_path and os.path.exists(model_path):
        # Load from checkpoint
        if args.model_name.startswith("dymn"):
            model = get_dymn(width_mult=NAME_TO_WIDTH(args.model_name), pretrained_name=None,
                            num_classes=num_classes, pretrain_final_temp=1.0)
        else:
            model = get_mobilenet(width_mult=NAME_TO_WIDTH(args.model_name), pretrained_name=None,
                                 head_type=args.head_type, num_classes=num_classes)
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint)
        print(f"Loaded model from: {model_path}")
    else:
        raise ValueError(f"Model path does not exist: {model_path}")

    model.to(device)
    model.eval()

    # Preprocessing
    mel = AugmentMelSTFT(n_mels=n_mels, sr=sample_rate, win_length=window_size, hopsize=hop_size)
    mel.to(device)
    mel.eval()

    # Load and preprocess audio
    waveform, _ = librosa.load(audio_path, sr=sample_rate, mono=True)
    clip_length = 5 * sample_rate  # 5 seconds
    waveform = pad_or_truncate(waveform, clip_length)
    waveform = torch.from_numpy(waveform[None, :]).to(device)

    # Run inference
    with torch.no_grad(), autocast(device_type=device.type) if args.cuda else nullcontext():
        spec = mel(waveform)
        preds, _ = model(spec.unsqueeze(0))
    
    # Apply softmax to get probabilities
    probs = torch.softmax(preds.float(), dim=1).squeeze().cpu().numpy()
    
    # Get top predictions
    sorted_indexes = np.argsort(probs)[::-1]

    # Print results
    print("\n" + "="*60)
    print("Elephant Identification Results")
    print("="*60)
    print(f"Audio file: {audio_path}\n")
    
    for i, idx in enumerate(sorted_indexes):
        elephant_name = elephant_names[idx] if idx < len(elephant_names) else f"Elephant_{idx}"
        prob = probs[idx]
        marker = " <-- PREDICTED" if i == 0 else ""
        print(f"{elephant_name:20s}: {prob:.4f} ({prob*100:.2f}%){marker}")
    
    print("="*60 + "\n")
    
    # Return top prediction
    top_class = sorted_indexes[0]
    top_elephant = elephant_names[top_class] if top_class < len(elephant_names) else f"Elephant_{top_class}"
    top_prob = probs[top_class]
    
    return top_elephant, top_prob


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Inference for Individual Elephant Identification')
    
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model checkpoint (.pt file)')
    parser.add_argument('--model_name', type=str, default='mn10_as',
                       help='Model architecture name (e.g., mn10_as, dymn10_as)')
    parser.add_argument('--head_type', type=str, default="mlp")
    parser.add_argument('--num_classes', type=int, required=True,
                       help='Number of elephant classes')
    parser.add_argument('--elephant_names', type=str, default=None,
                       help='Comma-separated list of elephant names (e.g., "Ganga,Raja,Shanti")')
    parser.add_argument('--cuda', action='store_true', default=False)
    parser.add_argument('--audio_path', type=str, required=True,
                       help='Path to audio file for inference')

    # Preprocessing parameters
    parser.add_argument('--sample_rate', type=int, default=32000)
    parser.add_argument('--window_size', type=int, default=800)
    parser.add_argument('--hop_size', type=int, default=320)
    parser.add_argument('--n_mels', type=int, default=128)

    args = parser.parse_args()
    
    infer_elephant_identity(args)

