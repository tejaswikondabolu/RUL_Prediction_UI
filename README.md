# RUL Prediction Dashboard

A web-based dashboard for predicting the Remaining Useful Life (RUL) of bearings using vibration sensor data. Built with Streamlit and PyTorch.

## About the Project

This project implements a machine learning pipeline to predict bearing failure remaining useful life based on vibration signals. The dashboard allows users to:

- Upload trained neural network models (TCN, GRU, LSTM, Transformer)
- Generate synthetic vibration signals with configurable parameters
- Manually input pre-extracted features
- Upload real accelerometer data from the FEMTO Bearing Dataset

The predictions help in predictive maintenance by estimating how many operating cycles remain before a bearing fails.

## Dataset

### FEMTO Bearing Dataset (IEEE PHM 2012)
- Source: IEEE PHM 2012 Prognostics Challenge
- Contains vibration data from accelerated life tests on bearings
- Each file contains horizontal and vertical acceleration signals
- Sampling frequency: 25,600 Hz
- 20 consecutive files form a time window for prediction

### Features Extracted
15 time-domain and frequency-domain features per channel (30 total):

| Time Domain | Frequency Domain |
|-------------|-------------------|
| Mean | Spectral Centroid |
| RMS | Spectral Entropy |
| Std | Dominant Frequency |
| Variance | Band Power |
| Skewness | Freq RMS |
| Kurtosis | |
| Peak2Peak | |
| Crest Factor | |
| Shape Factor | |
| Impulse Factor | |

## Features

### 1. Model Loading
- Upload trained .pkl or .pth model files
- Configure RUL scale (min/max cycles)
- Model info displayed in sidebar

### 2. Synthetic Signal Generation (Tab 1)
- Generate artificial vibration signals
- Configure: amplitude, frequency, noise, DC offset
- Adjust degradation level (0 = healthy, 1 = failed)
- Real-time waveform preview for both channels
- Instant RUL prediction

### 3. Manual Features (Tab 2)
- Enter 30 feature values directly (15 per channel)
- Values replicated across 20 timesteps
- Useful for testing with pre-extracted features

### 4. Real CSV Upload (Tab 3)
- Upload multiple acc-*.csv files from FEMTO dataset
- Automatic feature extraction from each file
- Uses last 20 files as sliding window
- Visualize raw signal data

## UI Overview

### Header Section
- Project title with gradient styling
- Active model status indicator
- TCN/GRU/LSTM/Transformer model name display

### Results Dashboard
- **Predicted RUL** - Remaining cycles with health status badge
- **Remaining Life %** - Visual progress bar
- **Life Consumed** - Cycles used/estimated total
- **Gauge Chart** - Visual representation of remaining life
- **Feature Bar Chart** - Feature values at first timestep

### Health States
| State | RUL % | Badge |
|-------|-------|-------|
| Good | ≥50% | 🟢 Green |
| Warning | 20-50% | 🟡 Yellow |
| Critical | <20% | 🔴 Red |

### Prediction History
- Table of all predictions with run number, RUL cycles, RUL %, source
- Trend line chart showing RUL over multiple runs

## Requirements

```
streamlit
torch
numpy
pandas
plotly
scikit-learn
```

## Installation

```bash
pip install -r requirements.txt
```

## Running the Application

```bash
streamlit run app.py
```

The dashboard will open in your browser at `http://localhost:8501`.

## Configuration

- Window Size: 20 timesteps
- Max RUL Cap: 125 cycles
- Number of Features: 31 (30 + padding)
- Device: CPU (can be modified to use GPU)

## Model Architecture

The model accepts input shape: `(batch, 20, 31)` representing:
- 20 timesteps in a sliding window
- 31 features per timestep (30 extracted features + 1 padding)

Supported architectures: TCN, GRU, LSTM, Transformer

## License

This project is for educational/research purposes.