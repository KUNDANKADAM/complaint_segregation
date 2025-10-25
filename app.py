# -------------------------
# Imports
# -------------------------
import streamlit as st
import torch
from model import MultiTaskFinBERT, load_model
import pickle

# -------------------------
# Config
# -------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------
# Load Encoders
# -------------------------
le_product = pickle.load(open("le_product.pkl", "rb"))
le_department = pickle.load(open("le_department.pkl", "rb"))
le_priority = pickle.load(open("le_priority.pkl", "rb"))

# -------------------------
# Load Tokenizer & Model
# -------------------------
tokenizer, model = load_model(
    model_path="./finbert_multitask_model_fp16",
    num_product=len(le_product.classes_),
    num_department=len(le_department.classes_),
    num_priority=len(le_priority.classes_),
    device=DEVICE
)

# -------------------------
# Prediction Function
# -------------------------
def predict(text):
    inputs = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=256,
        return_tensors="pt"
    )
    input_ids = inputs['input_ids'].to(DEVICE)
    attention_mask = inputs['attention_mask'].to(DEVICE)

    with torch.no_grad():
        product_logits, department_logits, priority_logits = model(input_ids, attention_mask)
        product_pred = torch.argmax(product_logits, dim=1).cpu().item()
        department_pred = torch.argmax(department_logits, dim=1).cpu().item()
        priority_pred = torch.argmax(priority_logits, dim=1).cpu().item()

    return (
        le_product.inverse_transform([product_pred])[0],
        le_department.inverse_transform([department_pred])[0],
        le_priority.inverse_transform([priority_pred])[0]
    )

# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(page_title="Complaint Classifier", page_icon="💬", layout="centered")

st.title("💬 AI-Powered Complaint Classifier")
st.markdown("This app uses **FinBERT** fine-tuned on complaints data to predict:")
st.markdown("- 🏦 Product Type\n- 🏢 Department\n- 🚨 Priority Level")

st.divider()

user_input = st.text_area(
    "✍️ Enter your complaint text below:",
    height=150,
    placeholder="e.g. I lost my credit card and need a replacement urgently."
)

if st.button("🔍 Predict"):
    if not user_input.strip():
        st.warning("Please enter a complaint first.")
    else:
        with st.spinner("Analyzing complaint..."):
            product, department, priority = predict(user_input)

        st.success("✅ Prediction Complete!")
        st.markdown("### Results:")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f"**🏦 Product:**")
            st.info(product)
        with col2:
            st.markdown(f"**🏢 Department:**")
            st.info(department)
        with col3:
            st.markdown(f"**🚨 Priority:**")
            if priority == "High":
                st.error(priority)
            elif priority == "Medium":
                st.warning(priority)
            else:
                st.success(priority)

st.divider()
st.caption("Built by Kundan Kadam ⚡ — Powered by FinBERT & Streamlit")
