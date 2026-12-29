"""Streamlit UI for the Phishing URL Detection System.

Run:  streamlit run app.py
"""
import pandas as pd
import streamlit as st

from features import FEATURE_NAMES, extract_features, features_as_list
from model_loader import load_or_train

st.set_page_config(page_title="Phishing URL Detector", page_icon="🛡️")
st.title("🛡️ Phishing URL Detection System")
st.caption("Machine-learning based URL analysis")


@st.cache_resource
def load_model():
    return load_or_train()


model = load_model()
if model is None:
    st.error("No model found. Add model.pkl or data/urls.csv.")
    st.stop()

url = st.text_input("Enter a URL to check", placeholder="https://example.com/login")

if st.button("Analyze", type="primary") and url.strip():
    row = pd.DataFrame([features_as_list(url)], columns=FEATURE_NAMES)
    pred = int(model.predict(row)[0])
    proba = float(model.predict_proba(row)[0][1])

    if pred == 1:
        st.error(f"⚠️ PHISHING - likely malicious (confidence {proba:.1%})")
    else:
        st.success(f"✅ LEGITIMATE - looks safe (phishing probability {proba:.1%})")
    st.progress(min(max(proba, 0.0), 1.0), text="Phishing probability")

    feats = extract_features(url)
    st.subheader("Why? Extracted features")
    flags = []
    if feats["has_ip_address"]:
        flags.append("Uses an IP address instead of a domain name")
    if feats["has_at_symbol"]:
        flags.append("Contains '@' symbol")
    if not feats["uses_https"]:
        flags.append("Does not use HTTPS")
    if feats["suspicious_word_count"]:
        flags.append(f"Contains {feats['suspicious_word_count']} suspicious keyword(s)")
    if feats["is_shortener"]:
        flags.append("Uses a URL shortener")
    if feats["risky_tld"]:
        flags.append("Uses a high-risk top-level domain")
    if feats["num_subdomains"] > 2:
        flags.append("Has many subdomains")
    if feats["url_length"] > 75:
        flags.append("Unusually long URL")
    if flags:
        for f in flags:
            st.warning(f)
    else:
        st.info("No obvious red flags in the URL structure.")

    with st.expander("All feature values"):
        st.dataframe(pd.DataFrame(feats, index=["value"]).T)
