# SignSpeak: Real-Time Sign Language Recognition

This project implements real-time sign language recognition using **MediaPipe** and **Deep Learning (LSTM)**.

---

## Project Structure
```
SignSpeak/
│
├─ dataset/ # Gesture recordings (ignored by Git)
│   ├─ hello/
│   ├─ thankyou/
│   └─ iloveyou/
│
├─ models/ # Trained models (ignored by Git)
│
├─ venv/ # Python virtual environment (ignored by Git)
│
├─ capture.py # Script to record gestures
├─ train.py # Script to train LSTM model
├─ test.py # Real-time gesture recognition
├─ requirements.txt # Python dependencies
└─ README.md
```

---

## Setup & Initialization

### 1. Clone the Repository
```bash
git clone <your-repo-url>
cd SignSpeak
```

### 2. Create Python Virtual Environment
```bash
python -m venv venv
```

#### Activate Virtual Environment
- **Windows (PowerShell)**:
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```
- **Windows (CMD)**:
  ```cmd
  .\venv\Scripts\activate.bat
  ```
- **Linux / Mac**:
  ```bash
  source venv/bin/activate
  ```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Capture Dataset (Optional)
```bash
python capture.py
```
- **Keyboard Controls**:
  - `Space`: Record
  - `Q`: Quit
  - `W`: Reset

### 5. Train the Model
```bash
python train.py
```
- The trained model will be saved in `models/sign_model.h5`.

### 6. Test Real-Time Recognition
```bash
python test.py
```
- **Controls**:
  - `Q`: Quit
  - `R`: Reset sequence

---

## Notes
- Ensure single-hand visibility for accurate predictions.
- The `dataset` folder and `models` are excluded from Git to reduce repository size.
- Adjust `FRAMES_PER_GESTURE` in `train.py` and `test.py` if needed.

---

## Contributing

### Adding New Gestures
1. **Create a New Folder**:
   - Inside the `dataset/` directory, create a folder with the name of the new gesture (e.g., `wave/`).

2. **Record Gesture Data**:
   - Run the `capture.py` script:
     ```bash
     python capture.py
     ```
   - Save recordings in the newly created folder.

3. **Update Training Script**:
   - Modify `train.py` to include the new gesture in the dataset loading logic.

4. **Retrain the Model**:
   - Run the training script:
     ```bash
     python train.py
     ```

5. **Test the New Gesture**:
   - Use the `test.py` script to verify real-time recognition.

---