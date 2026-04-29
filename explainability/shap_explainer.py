import torch
import shap


class TextWrapper(torch.nn.Module):

    def __init__(self, model, tokenizer):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer

    def forward(self, texts):

        encoding = self.tokenizer(
            list(texts),
            truncation=True,
            padding="max_length",
            max_length=128,
            return_tensors="pt"
        )

        input_ids = encoding["input_ids"].to(next(self.model.parameters()).device)
        attention_mask = encoding["attention_mask"].to(next(self.model.parameters()).device)

        batch_size = input_ids.size(0)

        dummy_image = torch.zeros((batch_size,3,224,224)).to(input_ids.device)

        outputs = self.model(input_ids, attention_mask, dummy_image)

        return outputs.detach().cpu().numpy()


def explain_text(model, tokenizer, text):

    wrapped_model = TextWrapper(model, tokenizer)

    masker = shap.maskers.Text(tokenizer)

    explainer = shap.Explainer(wrapped_model, masker)

    shap_values = explainer([text])

    return shap_values