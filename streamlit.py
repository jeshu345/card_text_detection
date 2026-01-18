# streamlit.py

import streamlit as st
import cv2
import tempfile
import pandas as pd
import matplotlib.pyplot as plt

from main import run_ocr, extract_card_data

st.set_page_config(page_title="Visiting Card OCR", layout="wide")
st.title("📇 Visiting Card Information Extraction")

uploaded_file = st.file_uploader(
    "Upload Visiting Card Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(uploaded_file.read())
        image_path = tmp.name

    st.subheader("📷 Uploaded Image")
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    h, w, _ = image.shape
    if h > w:
        image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)

    st.image(image, use_container_width=True)

    st.subheader("🔍 OCR Detection")
    ocr_result = run_ocr(image_path)

    for detection in ocr_result:
        top_left = tuple(map(int, detection[0][0]))
        bottom_right = tuple(map(int, detection[0][2]))
        cv2.rectangle(image, top_left, bottom_right, (0, 255, 0), 2)

    st.image(image, use_container_width=True)

    st.subheader("📄 Extracted Information")
    extracted_data = extract_card_data(ocr_result)
    df = pd.DataFrame([extracted_data]).T
    df.columns = ["Value"]

    st.dataframe(df, use_container_width=True)
    