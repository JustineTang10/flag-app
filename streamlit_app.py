import streamlit as st
import os
from dotenv import load_dotenv

load_dotenv()

st.title("Flag Locator")
st.write(
    "testing"
)

uploaded_file = st.file_uploader("Upload a flag", type=["jpg", "jpeg", "png"])