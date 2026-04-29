import torch
from torch.utils.data import Dataset
from PIL import Image

from dataset.tokenizer import tokenizer
from dataset.image_transforms import image_transform


class MultimodalDataset(Dataset):

    def __init__(self, texts, image_paths, labels):

        self.texts = texts
        self.images = image_paths
        self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):

        text = self.texts[idx]

        encoding = tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=128,
            return_tensors="pt"
        )

        image = Image.open(self.images[idx]).convert("RGB")
        image = image_transform(image)

        label = torch.tensor(self.labels[idx])

        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "image": image,
            "label": label
        }