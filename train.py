# SignSpeak/train.py
import os
import cv2
import numpy as np
import mediapipe as mp
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# -----------------------------
# Config
# -----------------------------
DATASET_PATH = "dataset"          # path to your dataset folder
labels = ["hello", "thankyou", "iloveyou"]
label_map = {l: i for i, l in enumerate(labels)}
FRAMES_PER_GESTURE = 30           # fixed number of frames per gesture

# -----------------------------
# Helper: Normalize landmarks relative to wrist
# -----------------------------
def normalize_landmarks(landmarks):
    # landmarks: list of 63 floats [x1,y1,z1,...,x21,y21,z21]
    wrist = landmarks[0:3]
    norm_landmarks = []
    for i in range(0, len(landmarks), 3):
        x = landmarks[i] - wrist[0]
        y = landmarks[i+1] - wrist[1]
        z = landmarks[i+2] - wrist[2]
        norm_landmarks.extend([x, y, z])
    return norm_landmarks

# -----------------------------
# Extract Hand Landmarks
# -----------------------------
mp_hands = mp.solutions.hands
X, y = [], []

with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7) as hands:
    for label in labels:
        label_folder = os.path.join(DATASET_PATH, label)
        for recording in sorted(os.listdir(label_folder)):
            recording_folder = os.path.join(label_folder, recording)
            if not os.path.isdir(recording_folder):
                continue  # skip any files
            sequence = []
            for frame_file in sorted(os.listdir(recording_folder)):
                img_path = os.path.join(recording_folder, frame_file)
                img = cv2.imread(img_path)
                if img is None:
                    continue
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                result = hands.process(img_rgb)
                if result.multi_hand_landmarks:
                    hand = result.multi_hand_landmarks[0]
                    landmarks = []
                    for lm in hand.landmark:
                        landmarks.extend([lm.x, lm.y, lm.z])
                    landmarks = normalize_landmarks(landmarks)
                    sequence.append(landmarks)
            if len(sequence) > 0:
                # pad or truncate sequence to FRAMES_PER_GESTURE
                if len(sequence) < FRAMES_PER_GESTURE:
                    pad_len = FRAMES_PER_GESTURE - len(sequence)
                    sequence += [[0]*63]*pad_len
                elif len(sequence) > FRAMES_PER_GESTURE:
                    sequence = sequence[:FRAMES_PER_GESTURE]
                X.append(sequence)
                y.append(label_map[label])

X = np.array(X)
y = np.array(y)
print("Fixed Data shape:", X.shape, "Labels shape:", y.shape)

# -----------------------------
# Split Dataset
# -----------------------------
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Build LSTM Model
# -----------------------------
model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(FRAMES_PER_GESTURE, 63)),
    LSTM(64),
    Dense(64, activation='relu'),
    Dense(len(labels), activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# -----------------------------
# Train Model
# -----------------------------
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=4
)

# -----------------------------
# Save Model
# -----------------------------
os.makedirs("models", exist_ok=True)
model.save("models/sign_model.h5")
print("Model saved to models/sign_model.h5")
