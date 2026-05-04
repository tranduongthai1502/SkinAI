import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam import HiResCAM
from PIL import Image
import pandas as pd
import numpy as np

# ===== CONFIG =====
st.set_page_config(page_title="Skin AI", page_icon="🧴", layout="wide")

# ===== TRANSFORM =====
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])
# ===== CLASS =====
class_names = ['acne', 'eczema', 'normal', 'psoriasis']

# ===== LOAD MODEL =====
@st.cache_resource
def load_model():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 4)

    model.load_state_dict(torch.load("model.pth", map_location=device))
    model = model.to(device)
    model.eval()

    return model, device

model, device = load_model()

# ===== GRAD-CAM LAYER =====
target_layers = [model.layer3[-1]]                  

# ===== SOLUTIONS =====
solutions = {
    "acne": {
        "desc": "Mụn trứng cá",
        "advice": """
🔹 Rửa mặt 2 lần/ngày (dịu nhẹ)  
🔹 Dùng Salicylic Acid / Benzoyl Peroxide  
🔹 Tránh đồ dầu mỡ  
🔹 Không nặn mụn  
""",
        "risk": "🟡 Trung bình"
    },
    "eczema": {
        "desc": "Viêm da cơ địa",
        "advice": """
🔹 Dưỡng ẩm thường xuyên  
🔹 Tránh xà phòng mạnh  
🔹 Không gãi vùng da  
🔹 Dùng thuốc theo bác sĩ  
""",
        "risk": "🟠 Cao"
    },
    "psoriasis": {
        "desc": "Vảy nến",
        "advice": """
🔹 Dưỡng ẩm da  
🔹 Tránh stress  
🔹 Tắm nắng nhẹ  
🔹 Nên khám bác sĩ  
""",
        "risk": "🔴 Cao"
    },
    "normal": {
        "desc": "Da bình thường",
        "advice": """
🔹 Skincare cơ bản  
🔹 Chống nắng  
🔹 Ăn uống lành mạnh  
🔹 Uống đủ nước  
""",
        "risk": "🟢 Thấp"
    }
}
# ===== UI =====
st.markdown("## 🧴 Hệ thống nhận diện bệnh da bằng AI")
st.write("📤 Upload ảnh để hệ thống dự đoán")
st.markdown("---")

uploaded_files = st.file_uploader(
    "Chọn ảnh...",
    type=["jpg", "png", "jpeg"],
    accept_multiple_files=True
)

if uploaded_files:
    cols = st.columns(3)
    for idx, uploaded_file in enumerate(uploaded_files):
        with cols[idx % 3]:
            try:
                st.markdown(f"## 📷 Ảnh {idx+1}: {uploaded_file.name}")

                image = Image.open(uploaded_file).convert("RGB")

                col1, col2 = st.columns(2)

                with col1:
                    st.image(image, caption="Ảnh upload", width="stretch")

                # ===== PREDICT =====
                with st.spinner("🔍 Đang phân tích..."):
                    img = transform(image).unsqueeze(0).to(device)
                    img = img.float()

                    with torch.no_grad():
                        outputs = model(img)
                        probs = torch.softmax(outputs, dim=1)
                        confidence, pred = torch.max(probs, 1)

                    # ===== Grad-CAM =====
                    with HiResCAM(
                        model=model,
                        target_layers=target_layers,
                        ) as cam:
                        grayscale_cam = cam(
                            input_tensor=img,
                            targets=[ClassifierOutputTarget(pred.item())]
                        )[0]

                    rgb_img = np.array(image.resize((224, 224))).astype(np.float32) / 255.0
                    cam_image = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True, image_weight=0.7)

                predicted_class = class_names[pred.item()]
                info = solutions[predicted_class]

                with col2:
                    st.success(f"🟢 {info['desc']}")
                    st.metric("Độ tin cậy", f"{confidence.item()*100:.2f}%")

                    if "🔴" in info["risk"]:
                        st.error(f"⚠️ {info['risk']}")
                    elif "🟠" in info["risk"]:
                        st.warning(f"⚠️ {info['risk']}")
                    else:
                        st.success(f"⚠️ {info['risk']}")

                # ===== Grad-CAM =====
                st.subheader("🔥 Grad-CAM")

                col3, col4 = st.columns(2)

                with col3:
                    st.image(image, caption="Ảnh gốc", width="stretch")

                with col4:
                    st.image(cam_image, caption="AI tập trung", width="stretch")

                # ===== Chart =====
                prob_df = pd.DataFrame({
                    "Bệnh": class_names,
                    "Xác suất": probs.cpu().numpy()[0]
                })

                st.bar_chart(prob_df.set_index("Bệnh"))

                # ===== Top 3 =====
                top3_prob, top3_idx = torch.topk(probs, 3)

                for i in range(3):
                    st.write(f"👉 {class_names[top3_idx[0][i]]}: {top3_prob[0][i]*100:.2f}%")

                # ===== Advice =====
                st.info(info["advice"])

                if confidence.item() < 0.6:
                    st.error("⚠️ Độ tin cậy thấp")

                st.warning("⚠️Đây chỉ là AI và không thể thay thế bác sĩ")


            except Exception as e:
                st.error(f"❌ Lỗi ảnh {uploaded_file.name}: {e}")
        
    # ===== MODEL EVALUATION =====
    st.markdown("---")
    st.subheader("📊 Đánh giá mô hình")

    # Confusion Matrix
    try:
        st.image("confusion_matrix.png", caption="Confusion Matrix", width="stretch")
    except:
        st.info("Chưa có confusion matrix")

    # Classification Report
    try:
        with open("classification_report.txt", "r") as f:
            report = f.read()
        st.text(report)
    except:
        st.info("Chưa có classification report")