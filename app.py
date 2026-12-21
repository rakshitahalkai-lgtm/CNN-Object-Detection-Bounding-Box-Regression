from pathlib import Path
import io
import torch
from PIL import Image, ImageDraw
from flask import Flask, render_template, request
from torchvision import transforms
from model import CNNObjectDetector
from dataset import CLASS_NAMES

app = Flask(__name__)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = Path("model.pth")
model = CNNObjectDetector(num_classes=len(CLASS_NAMES)).to(DEVICE)
if MODEL_PATH.exists():
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
else:
    model = None

transform = transforms.Compose([transforms.Resize((128, 128)), transforms.ToTensor()])

@app.route("/", methods=["GET", "POST"])
def index():
    result_image = None
    prediction = None
    confidence = None
    box_text = None
    error = None

    if request.method == "POST":
        if model is None:
            error = "Model file not found. First run: python generate_dataset.py, then python train.py"
        elif "image" not in request.files or request.files["image"].filename == "":
            error = "Please choose an image file."
        else:
            try:
                image = Image.open(request.files["image"].stream).convert("RGB")
                original = image.copy()
                tensor = transform(image).unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    logits, boxes = model(tensor)
                    probabilities = torch.softmax(logits, dim=1)[0]
                    class_id = int(probabilities.argmax().item())
                    cx, cy, bw, bh = boxes[0].cpu().tolist()

                prediction = CLASS_NAMES[class_id]
                confidence = f"{probabilities[class_id].item()*100:.1f}%"
                box_text = f"x={cx:.3f}, y={cy:.3f}, width={bw:.3f}, height={bh:.3f}"

                w, h = original.size
                left = max(0, int((cx - bw/2) * w))
                top = max(0, int((cy - bh/2) * h))
                right = min(w-1, int((cx + bw/2) * w))
                bottom = min(h-1, int((cy + bh/2) * h))
                draw = ImageDraw.Draw(original)
                draw.rectangle((left, top, right, bottom), outline=(0, 190, 80), width=max(3, w//180))
                draw.text((left, max(0, top-18)), prediction, fill=(0, 130, 50))
                buffer = io.BytesIO()
                original.save(buffer, format="PNG")
                import base64
                result_image = base64.b64encode(buffer.getvalue()).decode("ascii")
            except Exception as exc:
                error = f"Could not process this image: {exc}"

    return render_template("index.html", result_image=result_image, prediction=prediction,
                           confidence=confidence, box_text=box_text, error=error)

if __name__ == "__main__":
    app.run(debug=True)
