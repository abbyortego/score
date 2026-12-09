import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel

class ResponseModel(nn.Module):
    def __init__(
        self, preference_model, importance_model, response_model="google-bert/bert-base-uncased", n_attributes=7
    ):
        super().__init__()

        self.preference_model = preference_model        # setting up models
        self.importance_model = importance_model
        self.response_model = BertModel.from_pretrained(response_model)
        hidden_size = self.response_model.config.hidden_size

        for param in self.preference_model.parameters():        # freeze pref and imp models (already trained)
            param.requires_grad = False
        #
        for param in self.importance_model.parameters():
            param.requires_grad = False
        #

        self.regression = nn.Linear(hidden_size, n_attributes)      # regression lyr for score prediction
    #

    def attention(self, Q, K, V, key_mask):
        # QK^T / sqrt(d_k)
        d_k = Q.size(-1)
        scores = torch.matmul(Q, K.transpose(-2, -1))
        scores = scores / (d_k ** 0.5)

        scores = scores.masked_fill(        # prevent attention to padding tokens
            key_mask.unsqueeze(1) == 0,
            torch.finfo(scores.dtype).min
        )
        
        attention_weights = F.softmax(scores, dim=-1)       # softmax

        return torch.matmul(attention_weights, V)       # attn mult by V
    # attention

    def masked_mean_pool(self, hidden_states, attention_mask):
        mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)

        summed = (hidden_states * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1)

        return summed / counts
    # masked_mean_pool

    def forward(
        self, 
        preference_input_ids, preference_attention_mask, 
        importance_input_ids, importance_attention_mask, 
        response_input_ids, response_attention_mask, labels=None
    ):

        with torch.no_grad():       # get models outputs
            preference_outputs = self.preference_model(
                input_ids=preference_input_ids,
                attention_mask=preference_attention_mask
            )

            importance_outputs = self.importance_model(
                input_ids=importance_input_ids,
                attention_mask=importance_attention_mask
            )
        #
        response_outputs = self.response_model(
            input_ids=response_input_ids,
            attention_mask=response_attention_mask
        )

        attended_V = self.attention(      # do the attention thing
            K = preference_outputs.last_hidden_state,
            Q = importance_outputs.last_hidden_state,
            V = response_outputs.last_hidden_state,
            key_mask=preference_attention_mask
        )
        pooled_V = self.masked_mean_pool(       # (B, L, h) >>> (B, h)
            attended_V,
            importance_attention_mask
        )

        scores = self.regression(pooled_V)        # do the regression thig

        loss = None
        if labels is not None:
            loss = F.mse_loss(scores, labels.float())
        #
        return {
            "loss": loss,
            "logits": scores
        }
    # forward

    def train(self, mode=True):
        super().train(mode)

        # Keep frozen models in evaluation mode
        self.preference_model.eval()
        self.importance_model.eval()

        return self
    # train
# ResponseModel