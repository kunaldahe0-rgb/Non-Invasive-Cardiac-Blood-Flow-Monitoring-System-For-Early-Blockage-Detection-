# IoT-Based Cardiac Monitoring System with ML-Powered Early Blockage Prediction

> A real-time, wearable-style cardiac monitoring device built on the ESP32 that captures **ECG** and **PPG** signals, measures **heart rate** and **SpO2**, streams data to the cloud, and uses **machine learning** to flag early signs of cardiac blockage, with alerts delivered to a dashboard and mobile app.

![Platform](https://img.shields.io/badge/Platform-ESP32-blue)
![Language](https://img.shields.io/badge/Firmware-C%2B%2B%20(Arduino)-orange)
![ML](https://img.shields.io/badge/ML-Python%20%7C%20scikit--learn-green)
![Status](https://img.shields.io/badge/Status-Final%20Year%20Project-brightgreen)

---

## Table of Contents
- [Overview](#overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Hardware](#hardware)
- [Software Stack](#software-stack)
- [Machine Learning Pipeline](#machine-learning-pipeline)
- [Results](#results)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Dashboard and Mobile App](#dashboard-and-mobile-app)
- [Future Work](#future-work)
- [Disclaimer](#disclaimer)
- [Author](#author)

---

## Overview

Cardiovascular diseases are among the leading causes of death worldwide, and many cases go undetected until a serious event occurs. This project presents a low-cost, portable IoT device that continuously monitors a patient's vitals and applies machine learning in the cloud to predict early signs of arterial blockage, so that users and caregivers can be alerted in time.

The system combines **embedded hardware**, **biomedical signal acquisition**, **cloud data processing**, and **machine learning** into a single end-to-end pipeline.

## Key Features

- **Real-time vitals**: heart rate, SpO2 and live ECG waveform
- **Dual-sensor sensing**: PPG (optical) and ECG (electrical) for richer cardiac features
- **On-device OLED display**: shows live BPM and SpO2 without needing a phone
- **ESP32 with Wi-Fi**: wireless streaming of sensor data to the cloud
- **Cloud processing**: filtering, feature extraction and inference on the server side
- **Multiple ML models trained and compared**, with **Random Forest** achieving the highest accuracy for early blockage prediction
- **Dashboard and mobile app**: live vitals, historical trends and instant alerts
- **Threshold + ML alerts**: critical vitals and predicted risk both trigger notifications

## System Architecture

```
 +-----------------+     +-----------------+     +------------------+
 |  ECG Sensor     |     |                 |     |   Cloud Backend  |
 |  (AD8232)       +---->+                 |     |  - Data storage  |
 +-----------------+     |     ESP32       +---->+  - Preprocessing |
 +-----------------+     |  (ADC, I2C,     | Wi-Fi  - Feature extr.  |
 |  PPG / SpO2     +---->+   Wi-Fi, MQTT/  |     |  - ML inference  |
 |  (MAX30102)     |     |   HTTP)         |     +--------+---------+
 +-----------------+     +-----------------+              |
                                                          v
                                          +-------------------------------+
                                          |  Dashboard / Mobile App       |
                                          |  Live vitals, trends, alerts  |
                                          +-------------------------------+
```

> Replace this with your own architecture diagram image: `docs/architecture.png`

## Hardware

![Hardware prototype](docs/images/hardware_prototype.jpg)
*Prototype: ESP32 boards, AD8232 ECG module, PPG finger sensor and OLED display, assembled on perfboard inside an enclosure.*

| Component | Purpose |
|-----------|---------|
| ESP32 DevKit (x2) | Microcontrollers with built-in Wi-Fi/Bluetooth. *(State the role of each, e.g. sensing/acquisition vs. display/cloud upload)* |
| AD8232 ECG module (3.5 mm jack) | ECG signal acquisition |
| PPG sensor (MAX30102 or equivalent) | Heart rate and SpO2 measurement from the fingertip |
| 0.96" I2C OLED display (SSD1306) | On-device display of live heart rate (bpm) and SpO2 |
| ECG electrodes and leads | Skin contact for ECG |
| Perfboard and plastic enclosure | Compact, portable assembly |
| USB power / Li-ion battery | Power supply |

### Pin Connections

| Sensor | Sensor Pin | ESP32 Pin |
|--------|-----------|-----------|
| AD8232 | OUTPUT | GPIO [xx] (ADC) |
| AD8232 | LO+ / LO- | GPIO [xx] / GPIO [xx] |
| AD8232 | SDN | GPIO [xx] / 3.3V |
| PPG sensor | SDA | GPIO 21 |
| PPG sensor | SCL | GPIO 22 |
| OLED (SSD1306) | SDA / SCL | GPIO 21 / GPIO 22 (shared I2C bus) |
| All | VCC / GND | 3.3V / GND |

> Update this table to match your actual wiring and add your circuit diagram at `hardware/circuit_diagram.png`.

## Software Stack

- **Firmware**: C++ (Arduino framework / ESP-IDF) on ESP32
- **Communication**: Wi-Fi with MQTT / HTTP / WebSockets *(keep whichever you used)*
- **Cloud**: *(Firebase / AWS IoT / ThingSpeak / custom Flask server, fill in yours)*
- **ML**: Python, NumPy, Pandas, SciPy, scikit-learn
- **Dashboard / App**: *(Web dashboard, Flutter, React Native, MIT App Inventor, Blynk, etc.)*

## Machine Learning Pipeline

1. **Data collection**: ECG and PPG recordings from the device, supplemented by *(dataset name, e.g. MIT-BIH, PhysioNet, UCI Cleveland Heart Disease)*
2. **Preprocessing**: band-pass / notch filtering, baseline wander removal, normalization
3. **Feature extraction**: heart rate, HRV metrics, R-peak intervals, QRS characteristics, SpO2, PPG morphology features
4. **Model training**: multiple classifiers trained and compared:
   - Logistic Regression
   - Support Vector Machine (SVM)
   - K-Nearest Neighbors (KNN)
   - Decision Tree
   - **Random Forest** (best performing)
   - *(add any others you tried)*
5. **Evaluation**: accuracy, precision, recall, F1-score, confusion matrix
6. **Deployment**: the best model is served in the cloud and runs inference on incoming data to raise alerts

## Results

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Logistic Regression | [xx]% | [xx] | [xx] | [xx] |
| SVM | [xx]% | [xx] | [xx] | [xx] |
| KNN | [xx]% | [xx] | [xx] | [xx] |
| Decision Tree | [xx]% | [xx] | [xx] | [xx] |
| **Random Forest** | **[xx]%** | **[xx]** | **[xx]** | **[xx]** |

Random Forest delivered the best performance for early blockage prediction, likely because it handles non-linear feature interactions well and is robust to noisy physiological signals.

> Add your confusion matrix, ROC curves and sample ECG/PPG plots to `docs/results/`.

## Repository Structure

```
.
├── firmware/              # ESP32 code (sensor reading, Wi-Fi, cloud upload)
├── hardware/              # Circuit diagrams, schematics, BOM
├── ml/
│   ├── data/              # Datasets (or links to them)
│   ├── notebooks/         # Training and evaluation notebooks
│   ├── models/            # Saved models (e.g. random_forest.pkl)
│   └── train.py
├── cloud/                 # Backend / API / inference service
├── app/                   # Dashboard and mobile app source
├── docs/                  # Report, PPT, images, demo media
├── requirements.txt
└── README.md
```

## Getting Started

### 1. Hardware setup
Wire the sensors to the ESP32 as described in the pin table above.

### 2. Flash the firmware
```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>/firmware
```
1. Open the firmware in Arduino IDE or PlatformIO
2. Install the required libraries (e.g. `MAX30105`, `WiFi`, `PubSubClient`, `ArduinoJson`)
3. Set your Wi-Fi credentials and cloud endpoint in `config.h`
4. Select the ESP32 board and upload

### 3. Train / run the ML model
```bash
cd ../ml
pip install -r requirements.txt
python train.py
```

### 4. Run the backend and dashboard
```bash
cd ../cloud
# Add your start command here, e.g.
python app.py
```

## Dashboard and Mobile App

- Live heart rate, SpO2 and ECG waveform
- Historical trends and session logs
- Real-time alerts for abnormal vitals and predicted blockage risk

> Add screenshots: `docs/screenshots/dashboard.png`, `docs/screenshots/app.png`

## Demo

*(Add a short GIF or YouTube link showing the device, live ECG and the app alerts.)*

## Future Work

- Medical-grade validation with clinical data
- Edge ML inference (TinyML) directly on the ESP32
- Bluetooth Low Energy mode for offline use
- Additional sensors (blood pressure, temperature)
- Doctor/caregiver notification via SMS and email
- Miniaturized wearable PCB design

## Disclaimer

This project is an academic prototype built for educational and research purposes. It is **not** a certified medical device and must not be used for diagnosis or treatment decisions. Always consult a qualified healthcare professional.

## Author

**[Your Name]**
B.Tech / B.E. in [Your Branch], [Your College], [Year]
[LinkedIn](https://linkedin.com/in/your-profile) | [Email](mailto:your-email@example.com)

**Guide:** [Guide's Name]

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.
