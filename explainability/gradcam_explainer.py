import torch
from pytorch_grad_cam import GradCAM


class ImageWrapper(torch.nn.Module):
    """
    Wrapper so GradCAM can call the multimodal model using only the image.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        batch_size = images.size(0)

        # dummy text inputs
        input_ids = torch.zeros((batch_size, 128), dtype=torch.long).to(images.device)
        attention_mask = torch.ones((batch_size, 128), dtype=torch.long).to(images.device)

        return self.model(input_ids, attention_mask, images)


def generate_gradcam(model, image_tensor):

    wrapped_model = ImageWrapper(model)

    target_layer = model.image_encoder.resnet.layer4[-1]

    cam = GradCAM(
        model=wrapped_model,
        target_layers=[target_layer]
    )

    grayscale_cam = cam(input_tensor=image_tensor.unsqueeze(0))

    return grayscale_cam[0]