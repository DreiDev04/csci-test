import cv2
import os
import time
import mediapipe as mp

# Labels and dataset path
labels = ["hello", "thankyou", "iloveyou"]
DATASET_PATH = "dataset"

# Recording configuration
FRAMES_PER_GESTURE = 30  # ~1 second at 30 FPS
RECORDINGS_PER_LABEL = 30  # total 1-second gestures per label

# Create folders for labels
for label in labels:
    os.makedirs(os.path.join(DATASET_PATH, label), exist_ok=True)

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

with mp_hands.Hands(max_num_hands=1,
                    min_detection_confidence=0.7,
                    min_tracking_confidence=0.7) as hands:

    for label in labels:
        print(f"Start recording for label: {label}")

        for recording_index in range(RECORDINGS_PER_LABEL):
            # Create folder for this recording
            recording_folder = os.path.join(DATASET_PATH, label, str(recording_index))
            os.makedirs(recording_folder, exist_ok=True)

            print(f"Press SPACE to record 1-second gesture {recording_index}/{RECORDINGS_PER_LABEL} for {label}")
            # Wait for SPACE to start
            while True:
                ret, frame = cap.read()
                if not ret:
                    continue
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = hands.process(rgb)
                if result.multi_hand_landmarks:
                    for handLms in result.multi_hand_landmarks:
                        mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

                cv2.putText(frame, f"Label: {label}", (10,30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
                cv2.putText(frame, f"Recording: {recording_index}/{RECORDINGS_PER_LABEL}", (10,60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
                cv2.imshow("Capture", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord(' '):
                    break
                elif key == ord('q'):
                    cap.release()
                    cv2.destroyAllWindows()
                    exit()

            # Capture 1-second gesture
            frames = []
            for i in range(FRAMES_PER_GESTURE):
                ret, frame = cap.read()
                if not ret:
                    continue
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = hands.process(rgb)
                if result.multi_hand_landmarks:
                    for handLms in result.multi_hand_landmarks:
                        mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
                frames.append(frame)
                cv2.putText(frame, f"Frame: {i+1}/{FRAMES_PER_GESTURE}", (10,90),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)
                cv2.imshow("Capture", frame)
                cv2.waitKey(1)

            # Save frames to subfolder
            for idx, f in enumerate(frames):
                filename = f"{idx}.jpg"
                cv2.imwrite(os.path.join(recording_folder, filename), f)

            print(f"Saved 1-second gesture {recording_index}/{RECORDINGS_PER_LABEL} for {label}")

cap.release()
cv2.destroyAllWindows()
