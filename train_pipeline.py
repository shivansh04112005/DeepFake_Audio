"""
train_pipeline.py — Deepfake Audio Detection
MARS Open Projects 2026

Usage:
    python train_pipeline.py --data_root data/for-norm --epochs 30 --batch_size 32
"""

import os, glob, random, argparse, warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, roc_curve
from sklearn.utils.class_weight import compute_class_weight
from scipy.optimize import brentq
from scipy.interpolate import interp1d
import librosa
from tqdm import tqdm

warnings.filterwarnings("ignore")


# ── Config defaults ────────────────────────────────────────────────────────────
SAMPLE_RATE    = 16000
DURATION       = 4
N_MELS         = 128
N_MFCC         = 40
HOP_LENGTH     = 512
N_FFT          = 2048
TARGET_FRAMES  = 128


# ── Audio utilities ────────────────────────────────────────────────────────────
def load_clip(path, sr=SAMPLE_RATE, dur=DURATION):
    y, _ = librosa.load(path, sr=sr, duration=dur, mono=True)
    target = sr * dur
    if len(y) < target:
        y = np.pad(y, (0, target - len(y)))
    return y[:target]


def extract_features(wav, sr=SAMPLE_RATE):
    mel    = librosa.feature.melspectrogram(y=wav, sr=sr, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mfcc   = librosa.feature.mfcc(y=wav, sr=sr, n_mfcc=N_MFCC, hop_length=HOP_LENGTH)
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
    return np.stack([ch0, ch1, ch2], axis=0).astype(np.float32)


def fix_time(feat, target=TARGET_FRAMES):
    C, H, T = feat.shape
    if T >= target:
        return feat[:, :, :target]
    return np.concatenate([feat, np.zeros((C, H, target-T), dtype=np.float32)], axis=2)


def collect_files(split_dir):
    split_dir = Path(split_dir)
    data = []
    for label, cls in enumerate(["real", "fake"]):
        for ext in ["wav", "flac", "mp3", "ogg"]:
            files = glob.glob(str(split_dir / cls / f"**/*.{ext}"), recursive=True)
            data += [(f, label) for f in files]
    random.shuffle(data)
    return data


def build_feature_array(file_list, desc="Processing"):
    X, y = [], []
    for path, label in tqdm(file_list, desc=desc):
        try:
            wav  = load_clip(path)
            feat = fix_time(extract_features(wav))
            X.append(feat); y.append(label)
        except Exception:
            pass
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)


# ── Dataset ────────────────────────────────────────────────────────────────────
class AudioDataset(Dataset):
    def __init__(self, X, y, augment=False):
        self.X = torch.tensor(X)
        self.y = torch.tensor(y)
        self.augment = augment

    def __len__(self): return len(self.y)

    def _augment(self, x):
        x = x.clone()
        C, H, T = x.shape
        if random.random() < 0.5:
            fs = random.randint(0, H-20); fw = random.randint(5, 20)
            x[:, fs:fs+fw, :] = 0
        if random.random() < 0.5:
            ts = random.randint(0, T-20); tw = random.randint(5, 20)
            x[:, :, ts:ts+tw] = 0
        if random.random() < 0.3:
            x += torch.randn_like(x) * 0.02
        return x

    def __getitem__(self, idx):
        x = self.X[idx]
        return (self._augment(x) if self.augment else x), self.y[idx]


# ── Model ──────────────────────────────────────────────────────────────────────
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
    def __init__(self, dropout=0.4):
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
            nn.Linear(512, 256), nn.ReLU(True), nn.Dropout(dropout),
            nn.Linear(256, 64),  nn.ReLU(True), nn.Linear(64, 2),
        )

    def forward(self, x):
        z = self.cnn(x)
        B, C, F, T = z.shape
        z = z.permute(0, 3, 1, 2).reshape(B, T, C*F)
        z, _ = self.lstm(z)
        return self.head(z[:, -1, :])


# ── Train / Eval helpers ───────────────────────────────────────────────────────
def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train() if train else model.eval()
    total_loss = total = correct = 0
    all_probs, all_labels = [], []
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for X_b, y_b in loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            if train: optimizer.zero_grad()
            logits = model(X_b)
            loss   = criterion(logits, y_b)
            if train:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += loss.item() * len(y_b)
            correct    += (logits.argmax(1) == y_b).sum().item()
            total      += len(y_b)
            all_probs.extend(torch.softmax(logits,1)[:,1].detach().cpu().numpy())
            all_labels.extend(y_b.cpu().numpy())
    return total_loss/total, correct/total, np.array(all_probs), np.array(all_labels)


def compute_eer(labels, probs):
    fpr, tpr, _ = roc_curve(labels, probs)
    fnr = 1 - tpr
    return brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0., 1.)


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root",   default="data/for-norm")
    parser.add_argument("--model_out",   default="models/deepfake_detector.pt")
    parser.add_argument("--cache_dir",   default="data")
    parser.add_argument("--epochs",      type=int,   default=30)
    parser.add_argument("--batch_size",  type=int,   default=32)
    parser.add_argument("--lr",          type=float, default=1e-3)
    parser.add_argument("--val_split",   type=float, default=0.15)
    parser.add_argument("--no_cache",    action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    Path(args.model_out).parent.mkdir(exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)

    cache_x_tr = Path(args.cache_dir) / "X_train.npy"
    cache_y_tr = Path(args.cache_dir) / "y_train.npy"
    cache_x_te = Path(args.cache_dir) / "X_test.npy"
    cache_y_te = Path(args.cache_dir) / "y_test.npy"

    if not args.no_cache and cache_x_tr.exists():
        print("Loading from feature cache…")
        X_all = np.load(cache_x_tr); y_all = np.load(cache_y_tr)
        X_test= np.load(cache_x_te); y_test= np.load(cache_y_te)
    else:
        data_root = Path(args.data_root)
        tr_files  = collect_files(data_root / "training")
        te_files  = collect_files(data_root / "testing")
        X_all, y_all = build_feature_array(tr_files, "Train features")
        X_test, y_test = build_feature_array(te_files, "Test features")
        np.save(cache_x_tr, X_all);  np.save(cache_y_tr, y_all)
        np.save(cache_x_te, X_test); np.save(cache_y_te, y_test)

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_all, y_all, test_size=args.val_split, stratify=y_all, random_state=42)
    print(f"Train: {len(X_tr)}  Val: {len(X_val)}  Test: {len(X_test)}")

    cw = compute_class_weight("balanced", classes=np.array([0,1]), y=y_tr)
    class_weights = torch.tensor(cw, dtype=torch.float32).to(device)

    tr_loader  = DataLoader(AudioDataset(X_tr,  y_tr,  augment=True),  args.batch_size, shuffle=True,  num_workers=2)
    val_loader = DataLoader(AudioDataset(X_val, y_val, augment=False), args.batch_size, shuffle=False, num_workers=2)
    te_loader  = DataLoader(AudioDataset(X_test,y_test,augment=False), args.batch_size, shuffle=False, num_workers=2)

    model     = DeepfakeDetector().to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_loss = float("inf")
    print("\nEpoch  | Tr Loss | Tr Acc | Val Loss | Val Acc")
    print("-" * 50)
    for epoch in range(1, args.epochs + 1):
        tl, ta, _, _ = run_epoch(model, tr_loader,  criterion, optimizer, device, train=True)
        vl, va, _, _ = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        scheduler.step()
        tag = ""
        if vl < best_val_loss:
            best_val_loss = vl
            torch.save(model.state_dict(), args.model_out)
            tag = " ✓"
        print(f"  {epoch:02d}   | {tl:.4f}  | {ta:.4f} | {vl:.4f}   | {va:.4f}{tag}")

    print(f"\nBest model saved → {args.model_out}")

    # ── Final evaluation ───────────────────────────────────────────────────────
    model.load_state_dict(torch.load(args.model_out, map_location=device))
    _, _, probs, labels = run_epoch(model, te_loader, criterion, optimizer, device, train=False)
    preds = (probs >= 0.5).astype(int)

    acc = accuracy_score(labels, preds)
    f1  = f1_score(labels, preds, average="macro")
    eer = compute_eer(labels, probs)
    report = classification_report(labels, preds, target_names=["Genuine","Deepfake"])
    cm = confusion_matrix(labels, preds)

    print("\n" + "="*50)
    print(f"  Accuracy : {acc*100:.2f}%  ({'PASS' if acc>=0.80 else 'FAIL'} ≥80%)")
    print(f"  Macro F1 : {f1:.4f}       ({'PASS' if f1>=0.80 else 'FAIL'} ≥0.80)")
    print(f"  EER      : {eer*100:.2f}%  ({'PASS' if eer<=0.12 else 'FAIL'} ≤12%)")
    print("="*50)
    print(report)
    print("Confusion Matrix:\n", cm)

    with open("outputs/performance_report.txt", "w") as f:
        f.write(f"Accuracy : {acc*100:.2f}%\n")
        f.write(f"Macro F1 : {f1:.4f}\n")
        f.write(f"EER      : {eer*100:.2f}%\n\n")
        f.write(report)
        f.write("\nConfusion Matrix:\n" + str(cm))
    print("Report saved to outputs/performance_report.txt")


if __name__ == "__main__":
    main()
