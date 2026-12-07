
# 🔊 SONAR Rock vs Mine Prediction

A Machine Learning project that predicts whether an object detected by SONAR signals is a **Rock (R)** or a **Mine (M)** using Logistic Regression.

The application provides a simple interactive web interface built with Streamlit, where users can enter SONAR signal values and receive predictions.

## 📌 Project Overview

SONAR (Sound Navigation and Ranging) uses sound waves to detect objects underwater.

This project uses a dataset containing 60 numerical features extracted from SONAR signals to train a machine learning classification model.

The trained model analyzes the input signal and classifies the detected object as either a Rock or a Mine.

## ✨ Features

- Predicts whether an object is a Rock or a Mine.
- Uses Logistic Regression for classification.
- Simple and user-friendly Streamlit interface.
- Accepts 60 comma-separated SONAR values.
- Displays prediction confidence.
- Displays model accuracy.
- Validates input values and formats.

## 🛠️ Technologies Used

- **Python** – Programming language
- **Pandas** – Data manipulation
- **NumPy** – Numerical computations
- **Scikit-learn** – Machine Learning
- **Streamlit** – Frontend web application
- **Jupyter Notebook** – Data analysis and experimentation

## 📂 Project Structure

```text
SONAR-rock-vs-mine-prediction/
│
├── app.py                  # Streamlit frontend and prediction
├── model.py                # Model-related code
├── data/
│   └── sonar_data.csv      # SONAR dataset
├── notebooks/
│   └── main.ipynb          # Model experimentation
├── .gitignore
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/SONAR-rock-vs-mine-prediction.git
```

### 2. Navigate to the Project Directory

```bash
cd SONAR-rock-vs-mine-prediction
```

### 3. Create a Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

If you don't have a requirements file, install the packages manually:

```bash
pip install streamlit pandas numpy scikit-learn
```

### 5. Run the Application

```bash
streamlit run app.py
```

The application will open in your default browser.

## 🧠 Machine Learning Model

| Component | Description |
|---|---|
| Problem Type | Binary Classification |
| Algorithm | Logistic Regression |
| Input Features | 60 SONAR features |
| Output Classes | Rock (R), Mine (M) |
| Evaluation | Test Accuracy |
| Interface | Streamlit |

## 📊 How It Works

1. SONAR signal data is loaded from the dataset.
2. The dataset is divided into training and testing sets.
3. Logistic Regression is trained using the training data.
4. The user enters 60 SONAR feature values.
5. The model processes the input and predicts the object class.
6. The application displays the prediction and confidence.

## 📥 Dataset

The project uses the SONAR dataset, which contains numerical measurements of sonar signals.

Each record consists of:
- 60 numerical input features.
- One output label:
  - `R` – Rock
  - `M` – Mine

**Note:** The dataset must be available in the `data/` directory for the application to work.

## 🚀 Future Improvements

- Experiment with additional classification algorithms.
- Improve model performance through hyperparameter tuning.
- Add visualizations for model evaluation.
- Deploy the application online.
- Compare different models using evaluation metrics.


## 📄 License

This project is developed for educational and academic purposes.
