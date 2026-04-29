# Multimodal Fake News Detection

This project is a deep learning-based system for detecting fake news using both text and image data. It leverages a multimodal neural network that combines BERT for text encoding and ResNet50 for image encoding, providing robust predictions and explainability features.

## Features
- **Multimodal Classification**: Uses both news text and associated images for fake/real news detection.
- **Streamlit Web App**: User-friendly interface for uploading news text and images, and viewing predictions.
- **Explainability**: Integrated Grad-CAM for image explanations and SHAP for text explanations.
- **Custom Dataset Support**: Easily extendable to new datasets with similar structure.

## Project Structure
```
app.py                  # Streamlit web app
train.py                # Model training script
predict.py              # Prediction and explainability script
config.py               # Configuration parameters
requirements.txt        # Python dependencies
multimodal_fake_news_model.pth  # Trained model weights
data/
  images/fake/real/     # Image data (fake & real)
  text/Fake.csv/True.csv# Text data (fake & real)
dataset/                # Data loading and preprocessing
models/                 # Model architectures
explainability/         # GradCAM & SHAP explainers
frontend/               # (Reserved for UI assets)
training/               # (Reserved for training utilities)
```

## Installation
1. **Clone the repository**
2. **Install dependencies** (recommended: use a virtual environment):
   ```bash
   pip install -r requirements.txt
   ```
3. **Download or prepare your dataset** in the `data/` folder as shown above.
4. **Download pretrained weights** for BERT and ResNet50 (handled automatically on first run).

## Usage
### 1. Web App
Run the Streamlit app:
```bash
streamlit run app.py
```
- Upload a news image and enter the news text.
- Click "Detect Fake News" to get predictions and explanations.

### 2. Training
To train the model from scratch:
```bash
python train.py
```

### 3. Prediction & Explainability
To run predictions and generate explanations from the command line:
```bash
python predict.py
```

## Model Details
- **Text Encoder**: BERT-base-uncased
- **Image Encoder**: ResNet50 (ImageNet pretrained)
- **Fusion**: Concatenation of text and image features, followed by a classifier
- **Loss**: CrossEntropyLoss

## Explainability
- **Grad-CAM**: Visualizes important regions in the input image for the model's decision.
- **SHAP**: Highlights important words in the input text.

## Requirements
- Python 3.8+
- PyTorch
- torchvision
- transformers
- streamlit
- scikit-learn
- pandas
- Pillow
- shap
- pytorch-grad-cam

(See `requirements.txt` for the full list.)

## Acknowledgements
- [BERT (Devlin et al.)](https://arxiv.org/abs/1810.04805)
- [ResNet (He et al.)](https://arxiv.org/abs/1512.03385)
- [PyTorch](https://pytorch.org/)
- [Streamlit](https://streamlit.io/)

## License
This project is for educational and research purposes.
