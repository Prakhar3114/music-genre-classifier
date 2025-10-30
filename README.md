# 🧠 Music Genre Classification using ML & Deep Learning

This project predicts the **genre of a song/audio file** using **Machine Learning (Random Forest)** and **Deep Learning (CNN with Spectrograms)**.  
It also features a beautiful **Streamlit web app** for interactive testing, confidence visualization, and spectrogram display.

---

## 🎯 Project Highlights
- 🎵 Audio feature extraction using **MFCCs** and **Spectrograms**
- 🤖 Two models:
  - **Random Forest Classifier** (trained on MFCC features)
  - **Convolutional Neural Network (CNN)** (trained on Spectrograms)
- 📊 Confidence score bar graph showing model predictions
- 🌈 Spectrogram visualization for uploaded audio
- 🖥️ Streamlit-based UI (dark themed, clean, minimal)

---

## 🧩 Tech Stack

| Category | Tools / Libraries |
|-----------|------------------|
| Programming | Python |
| ML / DL | Scikit-learn, TensorFlow / Keras |
| Audio Processing | Librosa, NumPy, Matplotlib |
| Web App | Streamlit |
| Model Persistence | Joblib, H5 |
| Visualization | Matplotlib, Seaborn |

---

## 📂 Project Structure
📁 MusicGenreClassifier/
│
├── app_rf.py # Streamlit app for Random Forest model
├── app_cnn.py # Streamlit app for CNN model
├── train_model_scaled_rf.py # RF model training with feature scaling
├── train_cnn_spectrogram.py # CNN training on spectrogram images
├── utils/
│ └── feature_extraction.py # MFCC extraction functions
│
├── models/ # Saved models (RF .joblib, CNN .h5)
├── features/ # Extracted MFCC CSVs (optional)
├── requirements.txt # Python dependencies
└── README.md # Project documentation

yaml
Copy code

---

## ⚙️ Setup Instructions

### 1️⃣ Clone this repository
```bash
git clone https://github.com/<your-username>/music-genre-classifier.git
cd music-genre-classifier
2️⃣ Create and activate a virtual environment
bash
Copy code
python -m venv venv
venv\Scripts\activate      # (Windows)
# or
source venv/bin/activate   # (Mac/Linux)
3️⃣ Install dependencies
bash
Copy code
pip install -r requirements.txt
4️⃣ (Optional) Train models
bash
Copy code
python train_model_scaled_rf.py
python train_cnn_spectrogram.py
5️⃣ Run the Streamlit app
bash
Copy code
streamlit run app_rf.py
or

bash
Copy code
streamlit run app_cnn.py
🎧 How It Works
Upload an audio file (.wav).

Extract MFCC or Spectrogram features.

Feed features into the trained model.

Get:

🎶 Predicted Genre

📈 Confidence Graph

🌈 Spectrogram Visualization

🧠 Model Details
🎼 Random Forest
Input Features: MFCCs

Accuracy: ~65–70% (can be tuned)

Uses scaled features for stable prediction

🎸 CNN Model
Input: Spectrogram images

Accuracy: ~80–85% (depending on dataset)

Learns temporal & frequency features

🚀 Future Improvements
Add CNN + LSTM hybrid model

Add auto dataset downloader (GTZAN)

Add side-by-side model comparison

Deploy on Streamlit Cloud / Hugging Face Spaces
