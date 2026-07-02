# 🏢 Building Heating Load Predictor

A web app that predicts a building's heating load from its architectural characteristics, using a Linear Regression model trained on the UCI Energy Efficiency dataset. Built with **Streamlit** and **scikit-learn**.

🔗 **Live demo:** https://energyefficiency-garqwsi2knddxgzh99yrju.streamlit.app/

---

## 📋 Overview

This app takes eight architectural features of a building — relative compactness, surface/wall/roof area, height, orientation, glazing area, and glazing area distribution — and predicts the building's **heating load** (the energy required to maintain a comfortable indoor temperature).

---

## 🗂️ Project Structure

```
energy-efficiency/
├── app.py                    # Streamlit web app (trains model at startup)
├── EnergyEfficiency.xlsx     # Training dataset (UCI Energy Efficiency)
├── requirements.txt          # Python dependencies
├── runtime.txt               # Pinned Python version for deployment
└── README.md
```

---

## 🧠 Model

- **Algorithm:** Linear Regression (scikit-learn)
- **Dataset:** [UCI Energy Efficiency dataset](https://archive.ics.uci.edu/dataset/242/energy+efficiency) (768 samples, 8 features, 2 targets)
- **Features used:**

  | Feature | Description |
  |---|---|
  | X1 | Relative Compactness |
  | X2 | Surface Area (m²) |
  | X3 | Wall Area (m²) |
  | X4 | Roof Area (m²) |
  | X5 | Overall Height (m) |
  | X6 | Orientation (2=N, 3=E, 4=S, 5=W) |
  | X7 | Glazing Area (fraction of floor area) |
  | X8 | Glazing Area Distribution (0-5) |

- **Target:** `Y1` — Heating Load (the dataset also includes `Y2`, Cooling Load, which this model does not predict)

| Metric | Description |
|---|---|
| MAE | Mean Absolute Error |
| MSE | Mean Squared Error |
| RMSE | Root Mean Squared Error |
| R² Score | Proportion of variance explained |

> The app trains the model fresh from `EnergyEfficiency.xlsx` every time it starts (cached via `@st.cache_resource`), using an 80/20 train/test split. There's no pickled model file, so there's no risk of scikit-learn version mismatches between your machine and the deployment environment.

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```
> On Windows, if `pip` isn't recognized, use `py -m pip install -r requirements.txt` instead.

### 3. Run the app locally
```bash
streamlit run app.py
```
> On Windows: `py -m streamlit run app.py`

The app will open automatically in your browser at `http://localhost:8501`.

---

## ☁️ Deploy to Streamlit Community Cloud (Free)

1. Push this repo to GitHub, with `app.py`, `EnergyEfficiency.xlsx`, `requirements.txt`, and `runtime.txt` all in the **root** folder (exact filenames — no spaces, no "(1)" suffixes; these are the most common causes of a broken deploy).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **"New app"**, select this repo and branch, and set the main file to `app.py`.
4. Click **Deploy** — Streamlit Cloud installs everything from `requirements.txt` automatically, using the Python version pinned in `runtime.txt`.
5. Copy the generated URL and share it, or add it to the top of this README.

---

## 🛠️ Tech Stack

- [Streamlit](https://streamlit.io/) — web app framework
- [scikit-learn](https://scikit-learn.org/) — model training
- [pandas](https://pandas.pydata.org/) / [numpy](https://numpy.org/) — data handling
- [openpyxl](https://openpyxl.readthedocs.io/) — required for pandas to read `.xlsx` files

---

## 📌 Notes

- Only `Y1` (Heating Load) is predicted. `Y2` (Cooling Load) is dropped along with `Y1` from the feature set but not modeled — a second model could be trained on `Y2` the same way if needed.
- Fully empty columns are dropped from the dataset before training (`dropna(axis=1, how="all")`), matching the original notebook.
- Features are used **unscaled** — no `StandardScaler` is applied, matching the original notebook.
