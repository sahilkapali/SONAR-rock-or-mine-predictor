
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# Page setup
st.set_page_config(
    page_title="SONAR Prediction",
    page_icon="🔊",
    layout="centered"
)

# Custom styling for readability
st.markdown("""
<style>
.stApp {
    background-color: #f4f7fb;
    color: #1e293b;
}

/* Headings */
h1, h2, h3 {
    color: #12345a !important;
    font-weight: 700;
}

/* Normal text */
p, label, .stMarkdown {
    color: #334155 !important;
    font-size: 16px;
}

/* Input area */
.stTextArea textarea {
    background-color: #ffffff !important;
    color: #111827 !important;
    border: 1px solid #94a3b8 !important;
    border-radius: 8px !important;
    font-size: 15px !important;
}

/* Button */
.stButton button {
    background-color: #2563eb;
    color: white !important;
    border-radius: 8px;
    border: none;
    font-weight: 600;
    padding: 10px;
}

.stButton button:hover {
    background-color: #1d4ed8;
}

/* Success and error messages */
div[data-testid="stAlert"] {
    border-radius: 8px;
    font-size: 16px;
}

/* Metrics */
div[data-testid="stMetric"] {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    padding: 15px;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)


# Train model
@st.cache_resource
def train_model():
    path = Path("data/sonar_data.csv")

    if not path.exists():
        path = Path("sonar_data.csv")

    data = pd.read_csv(path, header=None)

    X = data.iloc[:, :-1]
    y = data.iloc[:, -1]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.1,
        random_state=1,
        stratify=y
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    accuracy = model.score(X_test, y_test)

    return model, accuracy


# Main frontend
st.title("🔊 SONAR Rock vs Mine Prediction")

st.write(
    "This application uses Machine Learning to identify whether "
    "an object detected by SONAR is a Rock or a Mine."
)

st.divider()

st.subheader("Enter SONAR Values")

st.markdown(
    "**Instructions:** Enter exactly 60 numerical values, "
    "separated by commas. Each value must be between 0 and 1."
)

sonar_input = st.text_area(
    "SONAR Input",
    placeholder="Example: 0.02, 0.03, 0.04, 0.05, ...",
    height=130
)

if st.button("Predict Object", use_container_width=True):

    if not sonar_input.strip():
        st.error("Input is empty. Please enter your 60 SONAR values.")

    else:
        try:
            values = [float(x.strip()) for x in sonar_input.split(",")]

            if len(values) != 60:
                st.error(
                    f"Incorrect number of values: {len(values)}. "
                    "Please enter exactly 60 values."
                )

            elif not all(np.isfinite(v) for v in values):
                st.error("Invalid input: NaN and infinite values are not allowed.")

            elif not all(0 <= v <= 1 for v in values):
                st.error("Invalid range: Every value must be between 0 and 1.")

            else:
                model, accuracy = train_model()

                prediction = model.predict([values])[0]
                confidence = max(model.predict_proba([values])[0]) * 100

                st.divider()
                st.subheader("Prediction Result")

                if prediction == "R":
                    st.success("🪨 ROCK DETECTED — The object is predicted to be a Rock.")
                else:
                    st.error("💣 MINE DETECTED — The object is predicted to be a Mine.")

                col1, col2 = st.columns(2)

                col1.metric("Prediction Confidence", f"{confidence:.2f}%")
                col2.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

        except ValueError:
            st.error(
                "Invalid input format. Please enter numbers separated by commas only."
            )

        except FileNotFoundError:
            st.error(
                "Dataset file not found. Please check that "
                "'sonar_data.csv' is inside your data folder."
            )

        except Exception as e:
            st.error(f"Something went wrong: {e}")

st.divider()

st.caption("SONAR Rock vs Mine Prediction | Machine Learning Project")
