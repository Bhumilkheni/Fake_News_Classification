import pickle

import scipy.sparse
import streamlit as st

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="wide")

# ---------------- CUSTOM CSS ----------------
st.markdown(
    """
<style>

.stApp{
    background:#0f172a;
}

/* Header */
.header{
    text-align:center;
    padding:25px;
    border-radius:15px;
    background:linear-gradient(90deg,#2563eb,#06b6d4);
    color:white;
    margin-bottom:30px;
    box-shadow:0px 5px 20px rgba(0,0,0,0.3);
}

.header h1{
    font-size:45px;
}

.header p{
    font-size:18px;
}

/* Card */
.card{
    background:#1e293b;
    padding:20px;
    border-radius:15px;
    box-shadow:0px 4px 15px rgba(0,0,0,0.3);
}

/* Button */
.stButton>button{
    width:100%;
    background:#2563eb;
    color:white;
    border:none;
    border-radius:10px;
    height:55px;
    font-size:20px;
    font-weight:bold;
}

.stButton>button:hover{
    background:#1d4ed8;
}

/* Textbox */
textarea,input{
    border-radius:10px !important;
}

</style>
""",
    unsafe_allow_html=True,
)

# ---------------- HEADER ----------------

st.markdown(
    """
<div class='header'>
<h1>Fake News Detection</h1>
<p>Enter the title and news article to check whether it is Fake or Real.</p>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------- LOAD MODEL ----------------

model = pickle.load(open("Pickle/linear_svm.pkl", "rb"))
tfidf_title = pickle.load(open("Pickle/tfidf_title.pkl", "rb"))
tfidf_text = pickle.load(open("Pickle/tfidf_text.pkl", "rb"))

# ---------------- LAYOUT ----------------

left, right = st.columns([1, 1])

with left:

    st.subheader("News Title")

    title = st.text_input("", placeholder="Enter News Title...")

    st.subheader("News Content")

    text = st.text_area("", height=300, placeholder="Paste complete news article...")

    predict = st.button("Predict")

with right:

    st.subheader("About")

    st.info("""
This AI model uses **TF-IDF Vectorization**
and a **Linear SVM Classifier** trained on
thousands of real and fake news articles.

### Model Pipeline
- TF-IDF (Title)
- TF-IDF (Text)
- Linear SVM
    """)

    st.subheader("Tips")

    st.success("""
✔ Enter complete article

✔ Include title

✔ Avoid very short text
    """)

# ---------------- PREDICTION ----------------

if predict:

    if title and text:

        title_features = tfidf_title.transform([title])
        text_features = tfidf_text.transform([text])

        features = scipy.sparse.hstack([title_features, text_features])

        prediction = model.predict(features)

        st.divider()

        if prediction[0] == 1:

            st.markdown(
                """
<div style="background:#7f1d1d;
padding:25px;
border-radius:15px;
text-align:center;
font-size:30px;
font-weight:bold;
color:white;">
FAKE NEWS DETECTED
</div>
""",
                unsafe_allow_html=True,
            )

        else:

            st.markdown(
                """
<div style="background:#14532d;
padding:25px;
border-radius:15px;
text-align:center;
font-size:30px;
font-weight:bold;
color:white;">
REAL NEWS
</div>
""",
                unsafe_allow_html=True,
            )

    else:

        st.warning("Please enter both Title and News Content.")
