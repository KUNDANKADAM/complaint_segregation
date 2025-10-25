# -------------------------
# Imports
# -------------------------
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

# -------------------------
# Multi-task FinBERT Model
# -------------------------
class MultiTaskFinBERT(nn.Module):
    def __init__(self, model_name, num_product, num_department, num_priority):
        super(MultiTaskFinBERT, self).__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size
        self.product_head = nn.Linear(hidden_size, num_product)
        self.department_head = nn.Linear(hidden_size, num_department)
        self.priority_head = nn.Linear(hidden_size, num_priority)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_emb = outputs.last_hidden_state[:, 0, :]  # CLS token embedding
        product_logits = self.product_head(cls_emb)
        department_logits = self.department_head(cls_emb)
        priority_logits = self.priority_head(cls_emb)
        return product_logits, department_logits, priority_logits


# -------------------------
# Load Tokenizer & Model Function
# -------------------------
def load_model(model_path, num_product, num_department, num_priority, device):
    """
    Loads tokenizer and model for inference
    """
    MODEL_NAME = "yiyanghkust/finbert-tone"

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Initialize model
    model = MultiTaskFinBERT(MODEL_NAME, num_product, num_department, num_priority)

    # Load trained weights
    state_dict = torch.load(f"{model_path}/finbert_multitask_model_fp16.pth", map_location=device)
    model.load_state_dict(state_dict)

    # Move to device and set to eval
    model.to(device)
    model.eval()

    return tokenizer, model
