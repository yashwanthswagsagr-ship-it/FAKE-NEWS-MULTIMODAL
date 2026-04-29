import torch
from PIL import Image
import pandas as pd

from dataset.tokenizer import tokenizer
from dataset.image_transforms import image_transform
from models.multimodal_model import MultimodalModel
from explainability.gradcam_explainer import generate_gradcam
from explainability.shap_explainer import explain_text


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = MultimodalModel()
model.load_state_dict(torch.load("multimodal_fake_news_model.pth"))
model.to(device)

model.eval()


def predict(text, image_path):

    encoding = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=128,
        return_tensors="pt"
    )

    image = Image.open(image_path).convert("RGB")
    image = image_transform(image).unsqueeze(0)

    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)
    image = image.to(device)

    with torch.no_grad():

        outputs = model(
            input_ids,
            attention_mask,
            image
        )

        prediction = torch.argmax(outputs, dim=1)

    return prediction.item(), image


if __name__ == "__main__":

    text = "Breaking: miracle cure discovered by scientists"
    image_path = "data/images/fake/image_000.jpg"

    pred, image_tensor = predict(text, image_path)

    if pred == 0:
        print("Prediction: FAKE")
    else:
        print("Prediction: REAL")

    # -------------------------
    # GradCAM Explanation
    # -------------------------

    heatmap = generate_gradcam(model, image_tensor.squeeze(0))

    print("Grad-CAM heatmap generated")

    # -------------------------
    # SHAP Text Explanation
    # -------------------------

    explain_text(model, tokenizer, text)