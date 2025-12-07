# SignSpeak/test.py
import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
from collections import deque

FRAMES_PER_GESTURE = 30
labels = ["hello", "thankyou", "iloveyou"]
SMOOTH_WINDOW = 5  # number of predictions to smooth over

# Load model
model = load_model("models/sign_model.h5")

# Setup MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

sequence = []
predictions = deque(maxlen=SMOOTH_WINDOW)
last_displayed = None

def normalize_landmarks(landmarks):
    wrist = landmarks[0:3]
    norm_landmarks = []
    for i in range(0, len(landmarks), 3):
        x = landmarks[i] - wrist[0]
        y = landmarks[i+1] - wrist[1]
        z = landmarks[i+2] - wrist[2]
        norm_landmarks.extend([x, y, z])
    return norm_landmarks

cap = cv2.VideoCapture(0)

with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7) as hands:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(frame_rgb)

        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]
            mp_drawing.draw_landmarks(frame, hand, mp.solutions.hands.HAND_CONNECTIONS)

            landmarks = []
            for lm in hand.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
            landmarks = normalize_landmarks(landmarks)

            sequence.append(landmarks)
            if len(sequence) > FRAMES_PER_GESTURE:
                sequence = sequence[-FRAMES_PER_GESTURE:]

            if len(sequence) == FRAMES_PER_GESTURE:
                input_data = np.expand_dims(sequence, axis=0)
                pred = model.predict(input_data, verbose=0)
                gesture = labels[np.argmax(pred)]
                predictions.append(gesture)

                # smoothing: majority vote
                if len(predictions) == SMOOTH_WINDOW:
                    majority_gesture = max(set(predictions), key=predictions.count)
                    last_displayed = majority_gesture

        if last_displayed:
            cv2.putText(frame, f'Gesture: {last_displayed}', (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Sign Language Recognition", frame)

        key = cv2.waitKey(1)
        if key & 0xFF == ord('q'):
            break
        elif key & 0xFF == ord('r'):
            sequence = []
            predictions.clear()
            last_displayed = None

cap.release()
cv2.destroyAllWindows()
