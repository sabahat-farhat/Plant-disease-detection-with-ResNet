# Plant Disease Detection — CV Portfolio Project

Computer vision web app: upload a plant leaf photo, get an AI diagnosis across **38 disease classes** using ResNet-18 transfer learning.

## Stack

| Layer | Technology |
|-------|-----------|
| Model | ResNet-18 (torchvision) — pre-trained ImageNet, fine-tuned PlantVillage |
| Training | PyTorch + MLflow experiment tracking |
| Backend | FastAPI — multipart image upload, JSON response |
| Frontend | React + Vite + Tailwind — drag-and-drop upload, confidence bars |

## Quick Start

```bash
# 1. Setup (Python 3.11 required)
cd 04-cv-plant-disease
py -3.11 -m venv venv
venv\Scripts\activate
pip install -r backend/requirements.txt

# 2. Train (downloads PlantVillage automatically, ~7 min CPU)
python -m training.train

# 3. Backend
cd backend
uvicorn app.main:app --reload

# 4. Frontend (new terminal)
cd frontend
npm install
npm run dev
# → http://localhost:5173
```

## Key Concepts

- **Transfer Learning** — freeze all ResNet layers, retrain only the 512→38 classification head
- **Image Transforms** — resize to 224×224, normalize with ImageNet mean/std, augment (train only)
- **Softmax + Top-K** — convert raw logits to probabilities, display top 5
- **MLflow tracking** — every training run logs hyperparameters, loss, and accuracy
