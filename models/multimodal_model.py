import torch
from models.text_model import TextEncoder
from models.image_model import ImageEncoder


class MultimodalModel(torch.nn.Module):

    def __init__(self):

        super().__init__()

        self.text_encoder = TextEncoder()

        self.image_encoder = ImageEncoder()

        self.classifier = torch.nn.Sequential(

            torch.nn.Linear(768 + 2048, 512),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(512, 2)

        )

    def forward(
        self,
        input_ids,
        attention_mask,
        images
    ):

        text_features = self.text_encoder(
            input_ids,
            attention_mask
        )

        image_features = self.image_encoder(images)

        combined = torch.cat(
            (text_features, image_features),
            dim=1
        )

        output = self.classifier(combined)

        return output