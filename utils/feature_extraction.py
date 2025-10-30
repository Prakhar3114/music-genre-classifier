import os
import numpy as np
import librosa
import pandas as pd
from tqdm import tqdm
from pathlib import Path

# Image size for resizing spectrograms
IMG_SIZE = (128, 128)


def extract_features(data_dir):
    """
    Extract MFCC and Mel-spectrogram features from all audio files in the dataset.
    Each subfolder inside data_dir is treated as a separate genre.
    """
    X, y = [], []
    genres = sorted(os.listdir(data_dir))

    for genre in genres:
        folder_path = os.path.join(data_dir, genre)
        if not os.path.isdir(folder_path):
            continue

        print(f"🎧 Processing {genre}...")
        for filename in tqdm(os.listdir(folder_path), desc=f"{genre}", leave=False):
            if not filename.endswith(".wav"):
                continue

            file_path = os.path.join(folder_path, filename)

            try:
                # Load 30 seconds of audio
                y_audio, sr = librosa.load(file_path, duration=30)

                # Extract MFCCs
                mfcc = librosa.feature.mfcc(y=y_audio, sr=sr, n_mfcc=20)
                mfcc_scaled = np.mean(mfcc.T, axis=0)  # 1D array of 20 values

                # You could also extract other features (optional)
                # chroma = librosa.feature.chroma_stft(y=y_audio, sr=sr)
                # chroma_mean = np.mean(chroma.T, axis=0)

                # Add MFCCs to dataset
                X.append(mfcc_scaled)
                y.append(genre)

            except Exception as e:
                print(f"⚠️ Could not process {file_path}: {e}")

    return np.array(X), np.array(y)


def save_features(features, labels, output_csv):
    """
    Save extracted features and labels to a CSV file.
    """
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(features)
    df["label"] = labels
    df.to_csv(output_csv, index=False)

    print(f"✅ Features saved successfully to: {output_csv}")


if __name__ == "__main__":
    print("🎵 Extracting features...")

    dataset_path = r"C:\Users\prakh\PycharmProjects\PythonProject2\data"  # your dataset folder
    output_csv = r"features\mfcc_features.csv"

    features, labels = extract_features(dataset_path)
    save_features(features, labels, output_csv)

    print("✅ Feature extraction complete!")
    print(f"Total samples processed: {len(labels)}")
