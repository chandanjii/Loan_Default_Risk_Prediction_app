import streamlit as st
import pandas as pd
import joblib
from huggingface_hub import hf_hub_download

# ----------------------------------------------------------------------------
# CONFIG - change this to your actual Hugging Face repo id
# ----------------------------------------------------------------------------
HF_REPO_ID = "hugme4/loan-default-model"
HF_FILENAME = "loan_default_model.pkl"

st.set_page_config(page_title="Loan Default Risk Predictor", page_icon="\U0001F4B0", layout="centered")


# ----------------------------------------------------------------------------
# Load model (from Hugging Face Hub, cached so it only downloads once) and
# supporting metadata (bundled directly in this repo, small files)
# ----------------------------------------------------------------------------
@st.cache_resource
def load_model():
    model_path = hf_hub_download(repo_id=HF_REPO_ID, filename=HF_FILENAME)
    return joblib.load(model_path)


@st.cache_resource
def load_metadata():
    feature_columns = joblib.load("feature_columns.pkl")
    top_features = joblib.load("top_features.pkl")
    defaults = joblib.load("defaults.pkl")
    return feature_columns, top_features, defaults


model = load_model()
feature_columns, top_features, defaults = load_metadata()

st.title("Loan Default Risk Predictor")
st.caption(
    "Random Forest model trained on the Home Credit Default Risk dataset. "
    "Only the top predictive features are shown below; everything else is "
    "filled in with typical (median/mode) values from the training data."
)

# ----------------------------------------------------------------------------
# Build the input form
# Grouped/mapped from the 20 top features into friendly widgets.
# WALLSMATERIAL_MODE_* are 3 separate one-hot columns in the model -> combined
# into a single selectbox here for a sane UX.
# ----------------------------------------------------------------------------
st.subheader("Applicant details")

col1, col2 = st.columns(2)

with col1:
    ext_source_1 = st.slider("External credit score 1 (EXT_SOURCE_1)", 0.0, 1.0, float(defaults.get("EXT_SOURCE_1", 0.5)), 0.01)
    ext_source_2 = st.slider("External credit score 2 (EXT_SOURCE_2)", 0.0, 1.0, float(defaults.get("EXT_SOURCE_2", 0.5)), 0.01)
    ext_source_3 = st.slider("External credit score 3 (EXT_SOURCE_3)", 0.0, 1.0, float(defaults.get("EXT_SOURCE_3", 0.5)), 0.01)
    age_years = st.number_input("Age (years)", min_value=18, max_value=100, value=int(-defaults.get("DAYS_BIRTH", -14000) / 365))
    fam_members = st.number_input("Family members", min_value=1, max_value=20, value=int(defaults.get("CNT_FAM_MEMBERS", 2)))
    married = st.checkbox("Married", value=bool(defaults.get("NAME_FAMILY_STATUS_Married", 0)))
    higher_ed = st.checkbox("Higher education", value=bool(defaults.get("NAME_EDUCATION_TYPE_Higher education", 0)))

with col2:
    owns_car = st.checkbox("Owns a car", value=bool(defaults.get("FLAG_OWN_CAR", 0)))
    has_phone = st.checkbox("Has a phone on file", value=bool(defaults.get("FLAG_PHONE", 0)))
    phone_change_days_ago = st.number_input("Days since last phone number change", min_value=0, max_value=15000, value=int(-defaults.get("DAYS_LAST_PHONE_CHANGE", -700)))
    obs_30 = st.number_input("Observations of social circle (30 days)", min_value=0, max_value=50, value=int(defaults.get("OBS_30_CNT_SOCIAL_CIRCLE", 0)))
    obs_60 = st.number_input("Observations of social circle (60 days)", min_value=0, max_value=50, value=int(defaults.get("OBS_60_CNT_SOCIAL_CIRCLE", 0)))
    bureau_inquiries_year = st.number_input("Credit bureau inquiries (past year)", min_value=0, max_value=25, value=int(defaults.get("AMT_REQ_CREDIT_BUREAU_YEAR", 1)))
    house_block_flats = st.checkbox("Lives in a block of flats", value=bool(defaults.get("HOUSETYPE_MODE_block of flats", 0)))

st.subheader("Housing details")
col3, col4 = st.columns(2)
with col3:
    wall_material = st.selectbox("Wall material", ["Panel", "Stone/brick", "Unknown", "Other"], index=2)
with col4:
    floors_avg = st.slider("Floors max (normalized, avg)", 0.0, 1.0, float(defaults.get("FLOORSMAX_AVG", 0.17)), 0.01)
    floors_mode = st.slider("Floors max (normalized, mode)", 0.0, 1.0, float(defaults.get("FLOORSMAX_MODE", 0.17)), 0.01)

emergency_unknown = st.checkbox(
    "Emergency state info unknown/missing", value=bool(defaults.get("EMERGENCYSTATE_MODE_Unknown", 0))
)

# ----------------------------------------------------------------------------
# Build the full feature row: start from training defaults, overwrite with form values
# ----------------------------------------------------------------------------
def build_input_row():
    row = dict(defaults)  # start with medians/modes for every column

    row["EXT_SOURCE_1"] = ext_source_1
    row["EXT_SOURCE_2"] = ext_source_2
    row["EXT_SOURCE_3"] = ext_source_3
    row["DAYS_BIRTH"] = -age_years * 365
    row["CNT_FAM_MEMBERS"] = fam_members
    row["NAME_FAMILY_STATUS_Married"] = int(married)
    row["NAME_EDUCATION_TYPE_Higher education"] = int(higher_ed)
    row["FLAG_OWN_CAR"] = int(owns_car)
    row["FLAG_PHONE"] = int(has_phone)
    row["DAYS_LAST_PHONE_CHANGE"] = -phone_change_days_ago
    row["OBS_30_CNT_SOCIAL_CIRCLE"] = obs_30
    row["OBS_60_CNT_SOCIAL_CIRCLE"] = obs_60
    row["AMT_REQ_CREDIT_BUREAU_YEAR"] = bureau_inquiries_year
    row["HOUSETYPE_MODE_block of flats"] = int(house_block_flats)
    row["FLOORSMAX_AVG"] = floors_avg
    row["FLOORSMAX_MODE"] = floors_mode
    row["EMERGENCYSTATE_MODE_Unknown"] = int(emergency_unknown)

    # Wall material -> set the matching dummy to 1, others to 0
    row["WALLSMATERIAL_MODE_Panel"] = 1 if wall_material == "Panel" else 0
    row["WALLSMATERIAL_MODE_Stone, brick"] = 1 if wall_material == "Stone/brick" else 0
    row["WALLSMATERIAL_MODE_Unknown"] = 1 if wall_material == "Unknown" else 0

    # Build the row in the exact column order the model expects
    ordered = [row.get(col, 0) for col in feature_columns]
    return pd.DataFrame([ordered], columns=feature_columns)


st.divider()

if st.button("Predict default risk", type="primary"):
    input_df = build_input_row()
    prob = model.predict_proba(input_df)[0][1]
    prediction = model.predict(input_df)[0]

    st.metric("Predicted default probability", f"{prob * 100:.1f}%")

    if prediction == 1:
        st.error("Model prediction: HIGH RISK of default")
    else:
        st.success("Model prediction: LOW RISK of default")

    st.caption(
        "Note: this demo uses your 20 most important trained features; all other "
        "model inputs are filled with training-set medians/modes."
    )
