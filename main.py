import os
import io
import torch
import timm
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from torchvision import transforms, datasets
from PIL import Image

# =============================
# 1 Initialize FastAPI app
# =============================
app = FastAPI(title="Plant Disease Detection API", version="1.0")

# Allow CORS (so Flutter frontend can connect)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =============================
# 2️Device setup
# =============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("✅ Using device:", device)

# =============================
# 3 Safe unpickling + Model load
# =============================
torch.serialization.add_safe_globals([timm.models.convnext.ConvNeXt])

model_path = "./best_convnextv2_tiny_full.pth"
if not os.path.exists(model_path):
    raise FileNotFoundError(f"❌ Model file not found at {model_path}")

# Load model
model = torch.load(model_path, map_location=device, weights_only=False)
model.eval()
print("✅ Model loaded successfully!")

# =============================
# 4Load class names
# =============================
data_dir = "./Dataset"  # folder containing subfolders (class names)
if not os.path.exists(data_dir):
    raise FileNotFoundError(f"❌ Dataset folder not found at {data_dir}")

full_dataset = datasets.ImageFolder(data_dir)
class_names = full_dataset.classes
num_classes = len(class_names)
print(f"✅ Found {num_classes} classes: {class_names[:5]} ...")

# =============================
# 5 Preprocessing
# =============================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# =============================
# 6 API route for prediction
# =============================
@app.post("/predict")
async def predict_disease(file: UploadFile = File(...)):
    try:
        # Read image from request
        image_bytes = await file.read()
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        # Transform + predict
        img_tensor = transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = model(img_tensor)
            _, pred = torch.max(outputs, 1)

        predicted_class = class_names[pred.item()]

        return {"status": "success", "predicted_disease": predicted_class}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# =============================
# 7 Root route (optional)
# =============================
@app.get("/")
def root():
    return {"message": "🌿 Plant Disease Detection API is running!"}
