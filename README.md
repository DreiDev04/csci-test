# SignSpeak: Real-Time Sign Language Recognition

This project implements real-time sign language recognition using **MediaPipe** and **Deep Learning (LSTM)**.

---

## Project Structure

SignSpeak/
│
├─ dataset/ # Gesture recordings (ignored by Git)
│ ├─ hello/
│ ├─ thankyou/
│ └─ iloveyou/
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

yaml
Copy code

---

## Setup & Initialization

1. **Clone repository**
```bash
git clone <your-repo-url>
cd SignSpeak
Create Python virtual environment

bash
Copy code
python -m venv venv
Activate virtual environment

Windows (PowerShell)

powershell
Copy code
.\venv\Scripts\Activate.ps1
Windows (CMD)

cmd
Copy code
.\venv\Scripts\activate.bat
Linux / Mac

bash
Copy code
source venv/bin/activate
Install dependencies

bash
Copy code
pip install -r requirements.txt
Capture dataset (optional)

bash
Copy code
python capture.py
Use keyboard controls: space to record, q to quit, w to reset.

Train model

bash
Copy code
python train.py
Trained model will be saved in models/sign_model.h5.

Test real-time recognition

bash
Copy code
python test.py
Use webcam to perform gestures.

Controls: q to quit, r to reset sequence.

Notes
Ensure single-hand visibility for accurate predictions.

Dataset folder and models are excluded from Git to reduce repository size.

Adjust FRAMES_PER_GESTURE in train.py and test.py if needed.

vbnet
Copy code

This README gives a **step-by-step initialization guide**, covering virtual environment, dependencies, dataset, training, and testing.  

Do you want me to also **add a section for contributing / adding new gestures**?