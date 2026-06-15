"""
predict.py — Deepfake Audio Inference Script
MARS Open Projects 2026

Usage (single file):
    python predict.py --input sample.wav --model models/deepfake_detector.pt

Usage (CSV batch):
    python predict.py --csv files.csv --model models/deepfake_detector.pt --output results.csv

CSV format (input):
    filepath
    /path/to/audio1.wav
    /path/to/audio2.wav
    ...
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import librosa
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ── Constants ──────────────────────────────────────────────────────────────────
SAMPLE_RATE   = 16000
DURATION      = 4
N_MELS        = 128
N_MFCC        = 40
HOP_LENGTH    = 512
N_FFT         = 2048
TARGET_FRAMES = 128
LABELS        = {0: "Genuine (Human)", 1: "Deepfake (AI-Generated)"}


# ── Model (must match train_pipeline.py) ──────────────────────────────────────
class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(True),
            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c),
        )
        self.act = nn.ReLU(True)
    def forward(self, x): return self.act(x + self.net(x))


class DeepfakeDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(True), ResBlock(64), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(True), ResBlock(128), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.MaxPool2d((4, 1)), nn.Dropout2d(0.2),
        )
        self.lstm = nn.LSTM(256*4, 256, num_layers=2, batch_first=True, dropout=0.3, bidirectional=True)
        self.head = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(True), nn.Dropout(0.4),
            nn.Linear(256, 64),  nn.ReLU(True), nn.Linear(64, 2),
        )
    def forward(self, x):
        z = self.cnn(x)
        B, C, F, T = z.shape
        z = z.permute(0, 3, 1, 2).reshape(B, T, C*F)
        z, _ = self.lstm(z)
        return self.head(z[:, -1, :])


# ── Feature extraction ─────────────────────────────────────────────────────────
def load_clip(path):
    y, _ = librosa.load(path, sr=SAMPLE_RATE, duration=DURATION, mono=True)
    target = SAMPLE_RATE * DURATION
    if len(y) < target:
        y = np.pad(y, (0, target - len(y)))
    return y[:target]


def extract_features(wav):
    mel    = librosa.feature.melspectrogram(y=wav, sr=SAMPLE_RATE, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mfcc   = librosa.feature.mfcc(y=wav, sr=SAMPLE_RATE, n_mfcc=N_MFCC, hop_length=HOP_LENGTH)
    mfcc_d = librosa.feature.delta(mfcc)
    mfcc_d2= librosa.feature.delta(mfcc, order=2)
    T = mel_db.shape[1]

    def pad_rows(x):
        if x.shape[0] < N_MELS:
            x = np.vstack([x, np.zeros((N_MELS - x.shape[0], T))])
        return x[:N_MELS, :]

    def norm(x):
        mn, mx = x.min(), x.max()
        return np.zeros_like(x) if mx - mn < 1e-6 else 2*(x-mn)/(mx-mn)-1

    ch0 = norm(mel_db)
    ch1 = norm(pad_rows(mfcc_d))
    ch2 = norm(pad_rows(mfcc_d2))
    feat = np.stack([ch0, ch1, ch2], axis=0).astype(np.float32)
    C, H, T2 = feat.shape
    if T2 >= TARGET_FRAMES:
        feat = feat[:, :, :TARGET_FRAMES]
    else:
        feat = np.concatenate([feat, np.zeros((C, H, TARGET_FRAMES-T2), dtype=np.float32)], axis=2)
    return feat


def predict_file(path, model, device):
    """
    Returns dict with:
        verdict       : str  — "Genuine (Human)" or "Deepfake (AI-Generated)"
        label         : int  — 0 or 1
        confidence    : float — 0-100
        genuine_prob  : float — 0-100
        deepfake_prob : float — 0-100
    """
    wav  = load_clip(path)
    feat = extract_features(wav)
    x    = torch.tensor(feat).unsqueeze(0).to(device)   # (1, 3, 128, 128)

    model.eval()
    with torch.no_grad():
        logits = model(x)
        probs  = torch.softmax(logits, dim=1)[0].cpu().numpy()

    label = int(probs.argmax())
    return {
        "filepath"     : str(path),
        "verdict"      : LABELS[label],
        "label"        : label,
        "confidence"   : round(float(probs[label]) * 100, 2),
        "genuine_prob" : round(float(probs[0]) * 100, 2),
        "deepfake_prob": round(float(probs[1]) * 100, 2),
    }


def print_result(r):
    icon = "✓" if r["label"] == 0 else "⚠"
    print(f"\n{'='*50}")
    print(f"  File    : {Path(r['filepath']).name}")
    print(f"  Verdict : {icon} {r['verdict']}")
    print(f"  Confidence     : {r['confidence']}%")
    print(f"  Genuine prob   : {r['genuine_prob']}%")
    print(f"  Deepfake prob  : {r['deepfake_prob']}%")
    print(f"{'='*50}\n")


def main():
    parser = argparse.ArgumentParser(description="Deepfake Audio Detector — Inference")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input",  help="Single audio file path")
    group.add_argument("--csv",    help="CSV with 'filepath' column")
    parser.add_argument("--model", default="models/deepfake_detector.pt", help="Path to trained .pt model")
    parser.add_argument("--output",default="outputs/predictions.csv",     help="Output CSV path (batch mode)")
    parser.add_argument("--json",  action="store_true",                    help="Print JSON output (single mode)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load model
    model = DeepfakeDetector().to(device)
    model.load_state_dict(torch.load(args.model, map_location=device))
    model.eval()
    print(f"Model loaded from {args.model}  |  Device: {device}")

    if args.input:
        # ── Single file ────────────────────────────────────────────────────────
        result = predict_file(args.input, model, device)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print_result(result)

    else:
        # ── Batch CSV ──────────────────────────────────────────────────────────
        df = pd.read_csv(args.csv)
        if "filepath" not in df.columns:
            raise ValueError("CSV must have a 'filepath' column")

        results = []
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Predicting"):
            try:
                r = predict_file(row["filepath"], model, device)
                results.append(r)
            except Exception as e:
                results.append({
                    "filepath": row["filepath"], "verdict": "ERROR",
                    "label": -1, "confidence": 0,
                    "genuine_prob": 0, "deepfake_prob": 0,
                    "error": str(e)
                })

        out_df = pd.DataFrame(results)
        Path(args.output).parent.mkdir(exist_ok=True)
        out_df.to_csv(args.output, index=False)
        print(f"\nPredictions saved to {args.output}")
        print(out_df[["filepath", "verdict", "confidence"]].to_string(index=False))


if __name__ == "__main__":
    main()
