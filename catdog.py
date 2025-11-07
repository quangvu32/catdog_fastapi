from PIL import Image
import io
import torch
import torch.nn as nn
from torchvision import models, transforms
from fastapi import FastAPI, File, UploadFile
import uvicorn

app = FastAPI(title="Cat-Dog Classifier API")

# --- Load Model ---   
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = models.resnet18(pretrained=True)
model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 2)
model = model.to(device)

checkpoint = torch.load('catdog.pt', map_location=device)
model.load_state_dict(checkpoint)

# --- Data Preprocessing ---
IMAGE_WIDTH=128
IMAGE_HEIGHT=128
IMAGE_SIZE=(IMAGE_WIDTH, IMAGE_HEIGHT)

data_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize(size=IMAGE_SIZE),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

# --- Prediction Endpoint ---
@app.post('/predict')
async def predict(file: UploadFile=File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    transform_image = data_transform(image)
    transform_image = transform_image.unsqueeze(0).to(device)
    model.eval()
    
    with torch.no_grad():
        output = model(transform_image)
        probs = torch.softmax(output, dim=1)
        pred_class = torch.argmax(probs, dim=1).item()
        
    label = "dog" if pred_class == 1 else "cat"
    confidence = probs[0][pred_class].item()

    return {"File name": file.filename, "Prediction": label, "Confidence": round(confidence, 4)}

@app.get("/")
def home():
    return {"message": "Cat-Dog Histogram Classifier API is running!"}

if __name__ == "__main__":
    uvicorn.run(app, port=8000)
