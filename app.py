"""
app.py — Deepfake Audio Detection Streamlit Web App
MARS Open Projects 2026

Run:
    streamlit run app.py
"""

import io
import warnings
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import librosa
import librosa.display
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

warnings.filterwarnings("ignore")

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Deepfake Audio Detector",
    page_icon="🎙",
    layout="wide",
)

# ── Constants ──────────────────────────────────────────────────────────────────
SAMPLE_RATE   = 16000
DURATION      = 4
N_MELS        = 128
N_MFCC        = 40
HOP_LENGTH    = 512
N_FFT         = 2048
TARGET_FRAMES = 128
MODEL_PATH    = "models/deepfake_detector.pt"
LABELS        = {0: "Genuine (Human)", 1: "Deepfake (AI-Generated)"}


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
def load_clip(audio_bytes_or_path):
    if isinstance(audio_bytes_or_path, (str, Path)):
        y, sr = librosa.load(str(audio_bytes_or_path), sr=SAMPLE_RATE, duration=DURATION, mono=True)
    else:
        buf = io.BytesIO(audio_bytes_or_path)
        y, sr = librosa.load(buf, sr=SAMPLE_RATE, duration=DURATION, mono=True)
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

    feat = np.stack([norm(mel_db), norm(pad_rows(mfcc_d)), norm(pad_rows(mfcc_d2))], axis=0).astype(np.float32)
    C, H, T2 = feat.shape
    if T2 >= TARGET_FRAMES:
        return feat[:, :, :TARGET_FRAMES]
    return np.concatenate([feat, np.zeros((C, H, TARGET_FRAMES-T2), dtype=np.float32)], axis=2)


@st.cache_resource
def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = DeepfakeDetector().to(device)
    if Path(MODEL_PATH).exists():
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()
        return model, device, True
    return model, device, False


def predict(wav, model, device):
    feat   = extract_features(wav)
    x      = torch.tensor(feat).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        logits = model(x)
        probs  = torch.softmax(logits, dim=1)[0].cpu().numpy()
    label = int(probs.argmax())
    return label, float(probs[0])*100, float(probs[1])*100


def plot_spectrogram(wav, title="Mel Spectrogram"):
    fig, ax = plt.subplots(figsize=(8, 3))
    mel = librosa.feature.melspectrogram(y=wav, sr=SAMPLE_RATE, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    img = librosa.display.specshow(mel_db, sr=SAMPLE_RATE, hop_length=HOP_LENGTH,
                                   x_axis="time", y_axis="mel", ax=ax, cmap="magma")
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    ax.set_title(title, fontsize=11)
    plt.tight_layout()
    return fig


def plot_waveform(wav):
    fig, ax = plt.subplots(figsize=(8, 2))
    times = np.linspace(0, DURATION, len(wav))
    ax.plot(times, wav, linewidth=0.6, color="#3498db", alpha=0.8)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude")
    ax.set_title("Waveform"); ax.set_xlim(0, DURATION)
    plt.tight_layout()
    return fig


# ── App ────────────────────────────────────────────────────────────────────────
def main():
    st.title("🎙 Deepfake Audio Detector")
    st.markdown("*Classify speech as Genuine (Human) or Deepfake (AI-Generated)*")

    model, device, model_loaded = load_model()

    if not model_loaded:
        st.warning(
            "⚠ No trained model found at `models/deepfake_detector.pt`.  "
            "Run `python train_pipeline.py` first, then restart the app."
        )

    tab1, tab2 = st.tabs(["🎧 Single File", "📂 Batch CSV"])

    # ── Tab 1: Single file ─────────────────────────────────────────────────────
    with tab1:
        uploaded = st.file_uploader(
            "Upload an audio file (WAV, MP3, FLAC, OGG)",
            type=["wav", "mp3", "flac", "ogg", "m4a"],
        )

        if uploaded:
            st.audio(uploaded, format=uploaded.type)
            audio_bytes = uploaded.read()

            col1, col2 = st.columns(2)

            with st.spinner("Extracting features…"):
                wav = load_clip(audio_bytes)

            with col1:
                st.pyplot(plot_waveform(wav))

            with col2:
                st.pyplot(plot_spectrogram(wav))

            if not model_loaded:
                st.error("Cannot run inference — model not found.")
            else:
                with st.spinner("Analyzing…"):
                    label, genuine_pct, deepfake_pct = predict(wav, model, device)

                verdict = LABELS[label]
                conf    = genuine_pct if label == 0 else deepfake_pct

                st.markdown("---")
                col_v, col_g, col_d = st.columns(3)

                if label == 0:
                    col_v.success(f"✅ **{verdict}**")
                else:
                    col_v.error(f"⚠️ **{verdict}**")

                col_g.metric("Genuine probability",  f"{genuine_pct:.1f}%")
                col_d.metric("Deepfake probability", f"{deepfake_pct:.1f}%")

                # Confidence bars
                st.markdown("**Signal confidence**")
                st.progress(int(genuine_pct),  text=f"Genuine: {genuine_pct:.1f}%")
                st.progress(int(deepfake_pct), text=f"Deepfake: {deepfake_pct:.1f}%")

                # MFCC feature plot
                with st.expander("View MFCC features"):
                    fig, ax = plt.subplots(figsize=(8, 3))
                    mfcc = librosa.feature.mfcc(y=wav, sr=SAMPLE_RATE, n_mfcc=N_MFCC, hop_length=HOP_LENGTH)
                    img  = librosa.display.specshow(mfcc, sr=SAMPLE_RATE, hop_length=HOP_LENGTH,
                                                    x_axis="time", ax=ax, cmap="coolwarm")
                    fig.colorbar(img, ax=ax)
                    ax.set_title("MFCCs"); plt.tight_layout()
                    st.pyplot(fig)

    # ── Tab 2: Batch CSV ───────────────────────────────────────────────────────
    with tab2:
        st.markdown(
            "Upload a CSV with a `filepath` column containing absolute paths to audio files."
        )
        csv_file = st.file_uploader("Upload CSV", type=["csv"])

        if csv_file and model_loaded:
            df = pd.read_csv(csv_file)
            if "filepath" not in df.columns:
                st.error("CSV must have a 'filepath' column.")
            else:
                st.dataframe(df.head())
                if st.button("Run batch inference"):
                    results = []
                    prog    = st.progress(0)
                    status  = st.empty()
                    total   = len(df)

                    for i, row in df.iterrows():
                        status.text(f"Processing {i+1}/{total}: {Path(row['filepath']).name}")
                        try:
                            wav = load_clip(row["filepath"])
                            label, gp, dp = predict(wav, model, device)
                            results.append({
                                "filepath"    : row["filepath"],
                                "verdict"     : LABELS[label],
                                "genuine_%"   : round(gp, 2),
                                "deepfake_%"  : round(dp, 2),
                                "confidence_%": round(max(gp, dp), 2),
                            })
                        except Exception as e:
                            results.append({"filepath": row["filepath"], "verdict": "ERROR", "error": str(e)})
                        prog.progress((i+1) / total)

                    status.empty()
                    result_df = pd.DataFrame(results)
                    st.success("Batch complete!")
                    st.dataframe(result_df)

                    # Download button
                    csv_out = result_df.to_csv(index=False).encode()
                    st.download_button("⬇ Download results CSV", csv_out, "predictions.csv", "text/csv")

                    # Summary chart
                    counts = result_df["verdict"].value_counts()
                    fig, ax = plt.subplots(figsize=(5, 3))
                    counts.plot(kind="bar", ax=ax, color=["#27ae60","#e74c3c"], edgecolor="white")
                    ax.set_title("Batch verdict distribution")
                    ax.set_xlabel(""); ax.set_ylabel("Count")
                    plt.tight_layout()
                    st.pyplot(fig)


if __name__ == "__main__":
    main()
