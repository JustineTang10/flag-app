import streamlit as st
import os
from dotenv import load_dotenv

load_dotenv()

st.title("Flag Locator")
st.write(
    "Let's start building! For help and inspiration, head over to [docs.streamlit.io](https://docs.streamlit.io/)."
)

uploaded_file = st.file_uploader("Upload a flag", type=["jpg", "jpeg", "png"])