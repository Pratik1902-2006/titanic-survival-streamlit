# InternCircle Project 05 — Titanic Survival Predictor (Streamlit ML Web App)

An interactive Streamlit web application that loads a trained Scikit-Learn `DecisionTreeClassifier` (`model.joblib`) and predicts passenger survival probability in real time.

## Repository Structure
- `app.py` — Streamlit web application with `@st.cache_resource` model loading, input widgets (`selectbox`, `radio`, `slider`), input validation, missing-file error handling, and `st.metric` prediction display.
- `model.joblib` — Serialized Scikit-Learn `DecisionTreeClassifier(max_depth=4)` trained on `["pclass", "sex", "age", "fare"]`.
- `requirements.txt` — Python dependencies for local execution and Streamlit Community Cloud deployment.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push `app.py`, `model.joblib`, and `requirements.txt` to a public GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io), select your repository, and set `app.py` as the main file path.
3. Click **Deploy** and test the public URL.
