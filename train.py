import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from collections import Counter

from dataset.text_loader import load_text_dataset
from dataset.image_loader import load_image_paths
from dataset.multimodal_dataset import MultimodalDataset

from models.multimodal_model import MultimodalModel

import config


# -----------------------------
# DEVICE
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# -----------------------------
# LOAD TEXT DATA
# -----------------------------
text_df = load_text_dataset(
    "data/text/Fake.csv",
    "data/text/True.csv"
)

texts = text_df["text"].tolist()
text_labels = text_df["label"].tolist()


# -----------------------------
# LOAD IMAGE DATA
# -----------------------------
image_data = load_image_paths("data/images")

image_paths = [x[0] for x in image_data]
image_labels = [x[1] for x in image_data]


# -----------------------------
# ALIGN DATA
# -----------------------------
min_size = min(len(texts), len(image_paths))

texts = texts[:min_size]
image_paths = image_paths[:min_size]
labels = image_labels[:min_size]


print("Dataset size:", min_size)
print("Label distribution:", Counter(labels))


# -----------------------------
# TRAIN TEST SPLIT
# -----------------------------
X_train, X_test, y_train, y_test, img_train, img_test = train_test_split(
    texts,
    labels,
    image_paths,
    test_size=0.2,
    random_state=42,
    stratify=labels
)


# -----------------------------
# DATASET
# -----------------------------
train_dataset = MultimodalDataset(
    X_train,
    img_train,
    y_train
)

train_loader = DataLoader(
    train_dataset,
    batch_size=config.BATCH_SIZE,
    shuffle=True
)


# -----------------------------
# MODEL
# -----------------------------
model = MultimodalModel().to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=config.LR
)

criterion = torch.nn.CrossEntropyLoss()


# -----------------------------
# TRAIN LOOP
# -----------------------------
for epoch in range(config.EPOCHS):

    model.train()
    total_loss = 0

    for batch_idx, batch in enumerate(train_loader):

        optimizer.zero_grad()

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        images = batch["image"].to(device)
        labels_batch = batch["label"].to(device)

        outputs = model(
            input_ids,
            attention_mask,
            images
        )

        loss = criterion(outputs, labels_batch)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if batch_idx % 50 == 0:
            print(
                f"Epoch {epoch} | Batch {batch_idx}/{len(train_loader)} | Loss {loss.item():.4f}"
            )

    print("Epoch:", epoch, "Total Loss:", total_loss)


# -----------------------------
# SAVE MODEL
# -----------------------------
torch.save(
    model.state_dict(),
    "multimodal_fake_news_model.pth"
)

print("Model saved successfully!")