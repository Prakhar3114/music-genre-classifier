import joblib
import librosa
import numpy as np

MODEL_PATH = "models/rf_genre_classifier.joblib"
SR = 22050
N_MFCC = 20

# Load trained model
model = joblib.load(MODEL_PATH)

# Choose a test file
audio_path = "C:\\Users\\prakh\\PycharmProjects\\PythonProject2\\data\\rock\\rock.00015.wav"

# Extract features
y_audio, sr = librosa.load(audio_path, sr=SR, duration=30)
mfcc = librosa.feature.mfcc(y=y_audio, sr=sr, n_mfcc=N_MFCC)
mfcc_scaled = np.mean(mfcc.T, axis=0).reshape(1, -1)

# Predict
predicted_genre = model.predict(mfcc_scaled)[0]
print(f"🎧 Predicted Genre: {predicted_genre}")
