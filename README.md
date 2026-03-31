# 🫀 Federated Learning for Heart Disease Prediction

> **Final Year Engineering Project**  
> Privacy-Preserving Machine Learning in Healthcare  
> Multiple hospitals collaborate to train an AI model — without sharing raw patient data.

---

## 📋 Table of Contents
- [Project Overview](#project-overview)
- [Folder Structure](#folder-structure)
- [Technologies Used](#technologies-used)
- [Quick Start](#quick-start)
- [How It Works](#how-it-works)
- [Configuration Options](#configuration-options)
- [Results](#results)
- [Streamlit UI](#streamlit-ui)
- [Privacy Mechanisms](#privacy-mechanisms)
- [Future Work](#future-work)

---

## 🏥 Project Overview

Heart disease is the **#1 cause of death globally**. Machine learning can predict it
with high accuracy — but training a good model requires large amounts of patient data.

**The problem:** Patient data is sensitive and protected by law (HIPAA, GDPR, DISHA).
Hospitals cannot simply share patient records with each other or a central server.

**The solution: Federated Learning (FL)**

```
Traditional ML:                    Federated Learning:
                                    
Hospital A ─┐                      Hospital A ─── trains locally ──► sends weights ─┐
Hospital B ─┼──► Central Server    Hospital B ─── trains locally ──► sends weights ─┼──► Server aggregates
Hospital C ─┘    (gets all data)   Hospital C ─── trains locally ──► sends weights ─┘    (gets NO raw data)
           ❌ Privacy violated                                                              ✅ Privacy preserved
```

---

## 📁 Folder Structure

```
federated_heart_disease/
│
├── data/
│   └── heart_disease_risk_dataset_earlymed.csv  ← Patient dataset (stays local in real deployment)
│
├── src/
│   ├── client/
│   │   └── hospital_client.py     ← Hospital node: local training + DP noise
│   ├── server/
│   │   └── federated_server.py    ← Central server: FedAvg aggregation
│   ├── models/
│   │   ├── heart_model.py         ← Neural network (pure NumPy, no framework needed)
│   │   └── centralized_baseline.py← Standard ML baseline for comparison
│   └── utils/
│       ├── data_preprocessor.py   ← Load, clean, normalize, split into hospital shards
│       ├── metrics.py             ← Accuracy, F1, ROC-AUC, confusion matrix
│       └── visualizer.py         ← All matplotlib/seaborn plots
│
├── streamlit_app/
│   └── app.py                     ← Interactive web UI
│
├── outputs/                       ← Generated plots (created by main.py)
│
├── main.py                        ← ⭐ MAIN ENTRY POINT — run this first
├── requirements.txt
└── README.md
```

---

## 🛠 Technologies Used

| Component | Technology |
|-----------|-----------|
| Language | Python 3.9+ |
| ML Model | Neural Network (NumPy) |
| Data Processing | Pandas, NumPy, Scikit-learn |
| Federated Learning | Custom FedAvg (compatible with Flower framework) |
| Visualisation | Matplotlib, Seaborn |
| UI | Streamlit |

> **Why pure NumPy for the model?**  
> Neural network parameters are plain numpy arrays → trivially serialisable  
> for federated aggregation, no framework version conflicts, runs anywhere.

---

## ⚡ Quick Start

### 1. Clone / set up the project

```bash
# Navigate to the project folder
cd federated_heart_disease

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate          # Linux/Mac
# venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the full federated learning pipeline

```bash
python main.py
```

This will:
- Train a federated model across 5 simulated hospitals for 10 rounds
- Train a centralized baseline for comparison
- Save all plots to `outputs/`
- Print a final comparison table

### 3. Launch the Streamlit UI

```bash
streamlit run streamlit_app/app.py
```

Open `http://localhost:8501` in your browser.

---

## ⚙️ Configuration Options

```bash
# 3 hospitals, 15 rounds
python main.py --hospitals 3 --rounds 15

# Non-IID split (different patient demographics per hospital — more realistic)
python main.py --non_iid

# Enable Differential Privacy (σ=0.005)
python main.py --dp_noise 0.005

# More local training per round
python main.py --local_epochs 10

# Only 80% of hospitals participate per round (simulates unavailability)
python main.py --fraction 0.8

# All options
python main.py --hospitals 5 --rounds 10 --local_epochs 5 \
               --lr 0.01 --batch_size 32 --fraction 1.0 \
               --dp_noise 0.0 --seed 42
```

---

## 🔄 How It Works

### FedAvg Algorithm (McMahan et al., 2017)

```
Initialise: Server creates global model weights W₀

For each round t = 1, 2, ..., T:
  1. Server selects K hospitals
  2. Server broadcasts Wₜ to all K hospitals
  3. Each hospital k trains locally:
       Wₖ = LocalTrain(Wₜ, local_data_k, epochs=E)
  4. Server aggregates (weighted average):
       Wₜ₊₁ = Σₖ (nₖ / n_total) × Wₖ
  5. Evaluate Wₜ₊₁ on global test set

Return: Final global model W_T
```

### Neural Network Architecture

```
Input: 18 clinical + lifestyle features (EarlyMed dataset)
  │
  ▼
Dense(32) + ReLU + Dropout(0.3)
  │
  ▼
Dense(16) + ReLU + Dropout(0.3)
  │
  ▼
Dense(1) + Sigmoid
  │
  ▼
Output: P(heart disease) ∈ [0, 1]
```

---

## 📊 Dataset Features

| Feature | Description |
|---------|-------------|
| age | Patient age in years |
| sex | Gender (1=Male, 0=Female) |
| cp | Chest pain type (0-3) |
| trestbps | Resting blood pressure (mmHg) |
| chol | Serum cholesterol (mg/dl) |
| fbs | Fasting blood sugar > 120 mg/dl |
| restecg | Resting ECG results (0-2) |
| thalach | Maximum heart rate achieved |
| exang | Exercise-induced angina |
| oldpeak | ST depression by exercise |
| slope | Slope of peak exercise ST segment |
| ca | Number of major vessels (0-4) |
| thal | Thalassemia type |
| **target** | **Heart disease present (1=Yes, 0=No)** |

---

## 📈 Results

Expected performance after 10 FL rounds with 5 hospitals:

| Metric | Centralized | Federated | Gap |
|--------|-------------|-----------|-----|
| Accuracy | ~0.87 | ~0.85 | ~2% |
| F1-Score | ~0.88 | ~0.86 | ~2% |
| ROC-AUC | ~0.93 | ~0.91 | ~2% |

> The ~2% accuracy gap is the **privacy tax** — a very acceptable trade-off
> given that Federated Learning eliminates all raw data sharing.

---

## 🖥 Streamlit UI Pages

| Page | Description |
|------|-------------|
| 🏠 Overview | FL architecture explanation + summary plots |
| 🏥 Hospital Setup | View how data is split across hospitals |
| 🔄 Train | Run FL training from the browser |
| 🩺 Predict | Enter patient data → get prediction |
| 📊 Compare | Centralized vs Federated metrics |
| 🔐 Privacy | Detailed privacy mechanism explanation |

---

## 🔐 Privacy Mechanisms

### 1. Federated Learning (Base)
- Raw patient data never leaves the hospital
- Only model weight updates (floating point arrays) are transmitted
- Aggregated weights cannot be inverted to recover patient records

### 2. Differential Privacy (Optional)
Enable with `--dp_noise 0.005`

```
Step 1: Clip weight tensor W to L2 norm ≤ C
Step 2: Add Gaussian noise N(0, σ²·C²·I)
Step 3: Send noisy weights to server
```

This provides **(ε, δ)-differential privacy** — a mathematical guarantee
that no single patient's data can significantly influence the model.

### 3. Secure Aggregation (Architecture)
In production, cryptographic protocols (Shamir's Secret Sharing,
homomorphic encryption) ensure the server only sees the *sum* of weights,
never individual hospital updates.

---

## 🚀 Future Work

1. **Flower Framework Integration** — Deploy on actual separate machines
2. **Homomorphic Encryption** — Server computes on encrypted weights
3. **Personalised FL** — Each hospital fine-tunes the global model locally
4. **Byzantine-robust Aggregation** — Handle malicious/faulty hospitals
5. **Asynchronous FL** — Hospitals train on their own schedule
6. **More Data Modalities** — ECG signals, imaging data

---

## 📚 References

1. McMahan, B. et al. (2017). *Communication-Efficient Learning of Deep Networks
   from Decentralized Data.* AISTATS.
2. Dwork, C. (2006). *Differential Privacy.* ICALP.
3. Bonawitz, K. et al. (2019). *Towards Federated Learning at Scale.* SysML.

---

## 👩‍💻 Author

**Final Year Engineering Project**  
Department of Computer Science / AI & ML  

> *"Building privacy-preserving AI for healthcare — because patient trust is non-negotiable."*
