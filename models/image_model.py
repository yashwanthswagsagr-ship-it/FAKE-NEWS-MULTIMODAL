import torch
import torchvision.models as models


class ImageEncoder(torch.nn.Module):

    def __init__(self):
        super().__init__()

        self.resnet = models.resnet50(pretrained=True)

        self.resnet.fc = torch.nn.Identity()

    def forward(self, x):

        return self.resnet(x)