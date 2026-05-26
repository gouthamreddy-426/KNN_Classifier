import streamlit as st
import pickle
import numpy as np

# -----------------------------
# PAGE CONFIG
# -----------------------------

st.set_page_config(
    page_title="KNN Regressor",
    page_icon="🏠",
    layout="centered"
)

# -----------------------------
# LOAD MODEL
# -----------------------------

model = pickle.load(
    open("models/knn_model.pkl", "rb")
)

scaler = pickle.load(
    open("models/scaler.pkl", "rb")
)

# -----------------------------
# CSS
# -----------------------------

st.markdown("""
<style>

.stApp{
    background: linear-gradient(
        135deg,
        #141e30,
        #243b55
    );
    color:white;
}

.title{
    text-align:center;
    font-size:42px;
    font-weight:bold;
    color:#00e6ff;
}

.card{
    background: rgba(255,255,255,0.1);
    padding:25px;
    border-radius:15px;
    margin-top:20px;
}

.stButton>button{
    width:100%;
    height:3em;
    border:none;
    border-radius:10px;
    background:linear-gradient(
        135deg,
        #00c6ff,
        #0072ff
    );
    color:white;
    font-size:18px;
    font-weight:bold;
}

.prediction{
    background:linear-gradient(
        135deg,
        #11998e,
        #38ef7d
    );
    padding:20px;
    border-radius:12px;
    text-align:center;
    font-size:26px;
    font-weight:bold;
    margin-top:20px;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# TITLE
# -----------------------------

st.markdown(
    '<div class="title">KNN House Price Prediction</div>',
    unsafe_allow_html=True
)

st.markdown('<div class="card">', unsafe_allow_html=True)

# -----------------------------
# INPUTS
# -----------------------------

area = st.number_input(
    "Area",
    min_value=100,
    max_value=10000,
    value=1000
)

bedrooms = st.number_input(
    "Bedrooms",
    min_value=1,
    max_value=10,
    value=2
)

bathrooms = st.number_input(
    "Bathrooms",
    min_value=1,
    max_value=10,
    value=2
)

# -----------------------------
# PREDICTION
# -----------------------------

if st.button("Predict Price"):

    features = np.array([
        [area, bedrooms, bathrooms]
    ])

    scaled_features = scaler.transform(features)

    prediction = model.predict(scaled_features)

    st.markdown(
        f'''
        <div class="prediction">
        Predicted Price: ₹ {prediction[0]:,.2f}
        </div>
        ''',
        unsafe_allow_html=True
    )

st.markdown('</div>', unsafe_allow_html=True)