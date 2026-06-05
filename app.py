import streamlit as st
import librosa
import numpy as np
import joblib
import warnings
import os

# Ignore warnings
warnings.filterwarnings('ignore')

# Streamlit page settings
st.set_page_config(
    page_title="Music Genre Classifier",
    page_icon="🎵",
    layout="centered"
)

# Load trained model and scaler
@st.cache_resource
def load_model():
    
    # Load saved model
    model = joblib.load('model/genre_model.pkl')
    
    # Load label encoder
    le = joblib.load('model/label_encoder.pkl')
    
    # Load feature scaler
    scaler = joblib.load('model/scaler.pkl')
    
    return model, le, scaler

# Store loaded files
model, le, scaler = load_model()

# Genre emojis
genre_emojis = {
    'blues': '🎷',
    'classical': '🎻',
    'country': '🤠',
    'disco': '🕺',
    'hiphop': '🎤',
    'jazz': '🎺',
    'metal': '🎸',
    'pop': '⭐',
    'reggae': '🌴',
    'rock': '🔥'
}

# Feature extraction function
def extract_features(file_path):

    # Load audio file
    y, sr = librosa.load(file_path, duration=30)

    # Store all features
    features = []

    # Audio length
    features.append(30.0)

    # Chroma STFT features
    chroma_stft = librosa.feature.chroma_stft(y=y, sr=sr)
    features.append(np.mean(chroma_stft).item())
    features.append(np.var(chroma_stft).item())

    # RMS features
    rms = librosa.feature.rms(y=y)
    features.append(np.mean(rms).item())
    features.append(np.var(rms).item())

    # Spectral centroid features
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    features.append(np.mean(spectral_centroid).item())
    features.append(np.var(spectral_centroid).item())

    # Spectral bandwidth features
    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    features.append(np.mean(spectral_bandwidth).item())
    features.append(np.var(spectral_bandwidth).item())

    # Spectral rolloff features
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    features.append(np.mean(rolloff).item())
    features.append(np.var(rolloff).item())

    # Zero crossing rate features
    zcr = librosa.feature.zero_crossing_rate(y)
    features.append(np.mean(zcr).item())
    features.append(np.var(zcr).item())

    # Tempogram features
    tempogram = librosa.feature.tempogram(y=y, sr=sr)
    features.append(np.mean(tempogram).item())
    features.append(np.var(tempogram).item())

    # Spectral contrast features
    spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    features.append(np.mean(spectral_contrast).item())
    features.append(np.var(spectral_contrast).item())

    # Tempo feature
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)

    # Handle tempo array safely
    if isinstance(tempo, np.ndarray):
        tempo = tempo[0] if len(tempo) > 0 else 120.0

    features.append(float(tempo))

    # MFCC features
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)

    for i in range(20):

        # Mean of MFCC
        features.append(np.mean(mfcc[i]).item())

        # Variance of MFCC
        features.append(np.var(mfcc[i]).item())

    # Convert features to numpy array
    features = np.array(features, dtype=np.float64)

    return features


# App title
st.title("🎵 AI Music Genre Classifier")

# App description
st.markdown(
    "Upload a `.wav` audio file and AI will predict its music genre!"
)

st.markdown("---")

# File uploader
uploaded_file = st.file_uploader(
    "📂 Upload WAV Audio File",
    type=["wav"]
)

# Prediction section
if uploaded_file is not None:

    # Temporary file path
    temp_file_path = "temp_audio.wav"

    # Save uploaded audio
    with open(temp_file_path, "wb") as f:
        f.write(uploaded_file.read())

    # Play uploaded audio
    st.audio(temp_file_path, format="audio/wav")

    # Predict button
    if st.button("🎯 Predict Genre", type="primary"):

        try:

            # Loading spinner
            with st.spinner("🔍 Analyzing audio..."):

                # Extract features
                features = extract_features(temp_file_path)

                # Reshape features
                features = features.reshape(1, -1)

                # Scale features
                features_scaled = scaler.transform(features)

                # Predict genre
                prediction = model.predict(features_scaled)

                # Predict probabilities
                probabilities = model.predict_proba(features_scaled)[0]

                # Decode predicted label
                predicted_genre = le.inverse_transform(prediction)[0]

                # Get emoji
                emoji = genre_emojis.get(predicted_genre, '🎵')

            st.markdown("---")

            # Show prediction
            st.markdown(
                f"## {emoji} Predicted Genre: "
                f"**{predicted_genre.upper()}**"
            )

            st.markdown("---")

            # Show confidence scores
            st.subheader("📊 Prediction Confidence")

            genre_probabilities = sorted(
                zip(le.classes_, probabilities),
                key=lambda x: x[1],
                reverse=True
            )

            for genre, prob in genre_probabilities:

                genre_emoji = genre_emojis.get(genre, '🎵')

                st.write(
                    f"{genre_emoji} "
                    f"**{genre.capitalize()}** "
                    f"— {prob * 100:.2f}%"
                )

                st.progress(float(prob))

        # Error handling
        except Exception as e:

            st.error(
                f"❌ Error processing audio file: {e}"
            )

        # Delete temporary file
        finally:

            if os.path.exists(temp_file_path):
                os.remove(temp_file_path)

# Sidebar section
with st.sidebar:

    # Project info
    st.header("ℹ️ About Project")

    st.write("**Model:** Random Forest Classifier")
    st.write("**Dataset:** GTZAN Genre Dataset")
    st.write("**Genres:** 10")
    st.write("**Accuracy:** ~78%")

    st.markdown("---")

    # Features used
    st.subheader("🎼 Features Used")

    st.write("• Chroma STFT")
    st.write("• RMS Energy")
    st.write("• Spectral Centroid")
    st.write("• Spectral Bandwidth")
    st.write("• Spectral Rolloff")
    st.write("• Zero Crossing Rate")
    st.write("• Tempogram")
    st.write("• Spectral Contrast")
    st.write("• Tempo")
    st.write("• MFCC Features")

    st.markdown("---")

    # Technologies used
    st.subheader("🛠 Technologies")

    st.write("• Python")
    st.write("• Streamlit")
    st.write("• Librosa")
    st.write("• Scikit-learn")
    st.write("• NumPy")

