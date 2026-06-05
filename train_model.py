import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

print("📂 Loading dataset...")
df = pd.read_csv('dataset/features_30_sec.csv')

# Drop filename column if present
df = df.drop(['filename'], axis=1, errors='ignore')

print(f"✅ Loaded {len(df)} songs")
print(f"🎵 Genres: {df['label'].unique()}")

# Separate features and labels
X = df.drop('label', axis=1).values
y = df['label'].values

# Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)

print(f"\n🏷️ Genre Mapping:")
for i, genre in enumerate(le.classes_):
    print(f"   {genre} → {i}")

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

print(f"\n📊 Training samples: {len(X_train)}")
print(f"📊 Testing samples:  {len(X_test)}")

# Train model
print("\n🌳 Training Random Forest...")
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)
print("✅ Training complete!")

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n🎯 Accuracy: {accuracy * 100:.2f}%")
print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(12, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title('Confusion Matrix — Music Genre Classification', fontsize=16)
plt.ylabel('Actual Genre')
plt.xlabel('Predicted Genre')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.show()
print("📊 Confusion matrix saved!")

# Save everything
joblib.dump(model, 'genre_model.pkl')
joblib.dump(le, 'label_encoder.pkl')
joblib.dump(scaler, 'scaler.pkl')

print("\n💾 Saved: genre_model.pkl, label_encoder.pkl, scaler.pkl")
print("🎉 Done! Now run: streamlit run app.py")