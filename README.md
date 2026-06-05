    # 🎵 AI Music Genre Classifier

Machine Learning based music genre classification system built using Python, Librosa, Scikit-learn, and Streamlit.

This project predicts the genre of uploaded `.wav` audio files using audio feature extraction and a trained Random Forest model.

---

# 🚀 Features

* Upload `.wav` audio files for genre prediction
* Audio feature extraction using Librosa
* Music genre prediction using Random Forest
* Confidence score visualization for all genres
* Interactive Streamlit web application
* Confusion matrix for model evaluation

---

# 🎼 Supported Genres

* Blues
* Classical
* Country
* Disco
* Hiphop
* Jazz
* Metal
* Pop
* Reggae
* Rock

---

# 🛠 Tech Stack

## Languages & Libraries

* Python
* NumPy
* Pandas
* Librosa
* Scikit-learn
* Matplotlib
* Seaborn
* Streamlit
* Joblib

---

# 📊 Machine Learning Workflow

* Audio preprocessing
* Feature extraction using Librosa
* Feature scaling using StandardScaler
* Label encoding
* Random Forest model training
* Model evaluation using confusion matrix
* Genre prediction and probability estimation

---

# 🎧 Audio Features Used

The model extracts 58 audio features including:

* Chroma STFT
* RMS Energy
* Spectral Centroid
* Spectral Bandwidth
* Spectral Rolloff
* Zero Crossing Rate
* Tempo
* Tempogram
* Spectral Contrast
* MFCC 1–20 (mean and variance)

---

# 📈 Model Evaluation

## Confusion Matrix

![Confusion Matrix](screenshots/confusion_matrix.png)

### Model Details

* Model: Random Forest Classifier
* Dataset: GTZAN Genre Dataset
* Genres: 10
* Accuracy: ~78%

---

# 📂 Project Structure

```bash
Music-Genre-Classifier/
│
├── app.py
├── train_model.py
├── README.md
├── requirements.txt
│
├── dataset/
│   └── features_30_sec.csv
│
├── model/
│   ├── genre_model.pkl
│   ├── label_encoder.pkl
│   └── scaler.pkl
│
├── screenshots/
│   └── confusion_matrix.png
```

---

# ▶️ How To Run

## 1. Clone Repository

```bash
git clone https://github.com/your-username/Music-Genre-Classifier.git
cd Music-Genre-Classifier
```

## 2. Install Required Libraries

```bash
pip install -r requirements.txt
```

## 3. Run Streamlit App

```bash
python -m streamlit run app.py
```

---

# 💡 Future Improvements

* Deep Learning based music classification
* Real-time audio prediction
* Better model accuracy
* Spectrogram visualization
* Cloud deployment using Streamlit Cloud or Render

---

# 📚 Learning Outcomes

Through this project, I explored:

* Audio signal processing
* Machine learning workflows
* Feature extraction techniques
* Streamlit application development
* Model evaluation and prediction systems

---

# 📫 Connect With Me

* LinkedIn: https://www.linkedin.com/in/shreya-rana-292367324/
* Email: [shreyarana1108@gmail.com](mailto:shreyarana1108@gmail.com)

# 🎵 AI Music Genre Classifier

## 🌐 Live Demo
https://music-genre-classifier-ij3huqobjb6wzb8zg9brya.streamlit.app/

Machine Learning based music genre classification system...
