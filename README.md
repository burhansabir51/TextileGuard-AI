# 🧵 TextileGuard AI
**Smart Factory Anomaly Detection & Predictive Maintenance Dashboard** (AI course project)


## Setup
1. pip install -r requirements.txt
2. Download the pump dataset from Kaggle and place the CSV in the data/ folder
3. python train_models.py
4. python train_real.py
5. streamlit run app.py

A live dashboard that watches 6 textile-mill machines (looms, spinning frame, carding machine,
dyeing machine, compressor), learns what "normal" looks like using 3 unsupervised ML models,
and raises alerts with the probable cause and a maintenance recommendation when a machine starts to fail.

## Features
- Live monitor: 6 machine health cards, 5 sensor charts per machine, health gauge, model scores
- 3 models + Ensemble: Isolation Forest, One-Class SVM, Local Outlier Factor
- Fault injection (6 fault types) + auto demo mode with random faults and repairs
- Alert engine (opens after 3 bad readings, closes after 6 good ones) with severity levels
- Root-cause diagnosis (fault signature matching) and maintenance recommendation
- Analytics: 7-day history, correlation heatmap, PCA view, detection rate by fault type
- Model Lab: precision/recall/F1/AUC, ROC curves, confusion matrix, threshold sweep
- Upload your own CSV and score it (column names can be written as `Motor Current` or `motor_current`); view all, anomaly-only or normal-only rows
- PDF report + CSV exports
- Business impact estimate (illustrative)
- **Real Data Lab:** the same models on a REAL water-pump dataset (220,320 readings, 52 sensors) with ROC, confusion matrix, timeline and an early-warning check

## Setup (Windows / Mac / Linux)
Use Python 3.10 - 3.12.
```bash
cd TextileGuard
python -m venv venv
venv\Scripts\activate          # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```
The browser opens at http://localhost:8501. The first start trains the models (about 15 seconds)
and saves them in `artifacts/`.

Optional: `python train_models.py` prints the model comparison table for your report.

## Real data (optional but recommended)
1. Download `sensor.csv` from Kaggle: *Pump Sensor Data* (nphantawee/pump-sensor-data)
2. Copy it into the **data** folder (`data/sensor.csv`)
3. Run the app, open **Real Data Lab**, click **Train on real data** (20-40 seconds, one time)
Or from the terminal: `python train_real.py`

## Folder structure
```
TextileGuard/
├── app.py              # Streamlit dashboard (all tabs)
├── real_tab.py         # Real Data Lab tab
├── train_models.py     # command-line training + metrics (simulated plant)
├── train_real.py       # command-line training + metrics (real pump data)
├── data/               # put sensor.csv here
├── requirements.txt
├── .streamlit/config.toml
└── core/
    ├── config.py          # machines, sensors, fault library (edit to change the factory)
    ├── data_generator.py  # synthetic sensor data
    ├── models.py          # 3 models, calibration, evaluation
    ├── real_data.py       # real pump data loading, split, training
    ├── live.py            # live simulation, alerts, health
    ├── diagnosis.py       # probable-cause matching
    └── reports.py         # PDF / CSV
```

## Important note
The live plant dashboard uses **simulated** data. The Real Data Lab uses a real public pump dataset. State this clearly in the project report.

## Run
Terminal 1:
streamlit run app.py
it Show You : Local Url : localhost:8501
And Network URL

Terminal 2: (While Terminal 1 Is Running)

Ngrok http 8501
it Gives Public Url:
https://lankiness-reproduce-opal.ngrok-free.dev


