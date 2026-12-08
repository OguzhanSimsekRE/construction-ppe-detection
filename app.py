
import streamlit as st
import pandas as pd
import io

from pathlib import Path
from PIL import Image, ImageOps
from ultralytics import YOLO

st.set_page_config(
    page_title="Construction PPE Detection",
    layout="wide"
)

@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "best.pt"
    return YOLO(str(model_path))

model = load_model()

st.title("Construction PPE Detection")

st.write(
    "Upload a construction site image to detect "
    "workers and personal protective equipment."
)

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = ImageOps.exif_transpose(
        Image.open(uploaded_file)
    ).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image)

    if st.button("Detect Objects"):

        result = model.predict(
            image,
            imgsz=640,
            conf=0.25,
            verbose=False
        )[0]

        output = Image.fromarray(
            result.plot()[:, :, ::-1]
        )

        with col2:
            st.subheader("Detection Result")
            st.image(output)

        st.metric(
            "Total Detected Objects",
            len(result.boxes)
        )

        detections = []

        for box in result.boxes:

            class_id = int(box.cls.item())
            confidence = float(box.conf.item())

            detections.append({
                "Object": model.names[class_id],
                "Confidence": f"{confidence:.2%}"
            })

        st.subheader("Detected Objects")

        if detections:
            st.dataframe(
                pd.DataFrame(detections),
                hide_index=True
            )
        else:
            st.info("No objects detected.")

        buffer = io.BytesIO()
        output.save(buffer, format="PNG")

        st.download_button(
            label="Download Detection Result",
            data=buffer.getvalue(),
            file_name="detection_result.png",
            mime="image/png",
            on_click="ignore"
        )
