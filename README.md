# Loan Default Risk Predictor App

A Streamlit app that predicts loan default risk using a Random Forest model
trained on the Home Credit Default Risk dataset.

The form takes the most important features. All other inputs are filled with
median/mode values from the training data.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

The model is downloaded from Hugging Face (`hugme4/loan-default-model`) on first run.
