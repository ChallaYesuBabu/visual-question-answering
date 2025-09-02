import streamlit as st
from PIL import Image
from transformers import BlipProcessor, BlipForQuestionAnswering
import torch

# Load model once
@st.cache_resource
def load_model():
    processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
    model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base")
    return processor, model

processor, model = load_model()

# Initialize session state for history
if "qa_history" not in st.session_state:
    st.session_state.qa_history = []

# App UI
st.title("🖼️ Visual Question Answering with BLIP")
st.write("Upload an image or take a picture, then ask multiple questions!")

# Choose input method
option = st.radio("Choose image input method:", ["Upload", "Camera"])

image = None
if option == "Upload":
    uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")

elif option == "Camera":
    camera_file = st.camera_input("Take a picture")
    if camera_file:
        image = Image.open(camera_file).convert("RGB")

# Ask a question
question = st.text_input("Enter your question:")

# Process and answer
if image is not None and question:
    st.image(image, caption="Selected Image", use_column_width=True)

    inputs = processor(image, question, return_tensors="pt")

    with torch.no_grad():
        out = model.generate(**inputs)

    answer = processor.tokenizer.decode(out[0], skip_special_tokens=True)

    # Store Q&A in session history
    st.session_state.qa_history.append((question, answer))

    st.subheader("Answer:")
    st.success(answer)

# Show Q&A History
if st.session_state.qa_history:
    st.subheader("📜 Q&A History")
    for i, (q, a) in enumerate(st.session_state.qa_history, 1):
        st.write(f"**Q{i}:** {q}")
        st.write(f"**A{i}:** {a}")
        st.markdown("---")

    # Prepare history text for download
    history_text = "\n".join([f"Q: {q}\nA: {a}\n" for q, a in st.session_state.qa_history])
    st.download_button("💾 Download Q&A History", history_text, file_name="qa_history.txt")
