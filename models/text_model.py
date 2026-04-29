import torch
from transformers import BertModel


class TextEncoder(torch.nn.Module):

    def __init__(self):
        super().__init__()

        self.bert = BertModel.from_pretrained(
            "bert-base-uncased"
        )

    def forward(self, input_ids, attention_mask):

        output = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        return output.pooler_output