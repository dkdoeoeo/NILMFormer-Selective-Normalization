#################################################################################################################
#
# @copyright : ©2025 EDF
# @author : Adrien Petralia
# @description : NILMFormer - NILMFormer Model Architecture
# Modified: bypass input normalization and output de-stationarization.
#
#################################################################################################################

import torch
import torch.nn as nn

from src.nilmformer.layers.transformer import EncoderLayer
from src.nilmformer.layers.embedding import DilatedBlock

from src.nilmformer.congif import NILMFormerConfig


class NILMFormer(nn.Module):
    def __init__(self, NFConfig: NILMFormerConfig):
        super().__init__()

        # ======== Validate some constraints ========#
        assert NFConfig.d_model % 4 == 0, "d_model must be divisible by 4."

        self.NFConfig = NFConfig

        c_in = NFConfig.c_in
        c_embedding = NFConfig.c_embedding
        c_out = NFConfig.c_out
        kernel_size = NFConfig.kernel_size
        kernel_size_head = NFConfig.kernel_size_head
        dilations = NFConfig.dilations
        conv_bias = NFConfig.conv_bias
        n_encoder_layers = NFConfig.n_encoder_layers
        d_model = NFConfig.d_model

        # ============ Embedding ============#
        d_model_ = 3 * d_model // 4  # e.g., if d_model=96 => d_model_=72

        self.EmbedBlock = DilatedBlock(
            c_in=c_in,
            c_out=d_model_,
            kernel_size=kernel_size,
            dilation_list=dilations,
            bias=conv_bias,
        )

        self.ProjEmbedding = nn.Conv1d(
            in_channels=c_embedding, out_channels=d_model // 4, kernel_size=1
        )

        self.ProjStats1 = nn.Linear(2, d_model)

        # ============ Encoder ============#
        layers = []
        for _ in range(n_encoder_layers):
            layers.append(EncoderLayer(NFConfig))
        layers.append(nn.LayerNorm(d_model))
        self.EncoderBlock = nn.Sequential(*layers)

        # ============ Downstream Task Head ============#
        self.DownstreamTaskHead = nn.Conv1d(
            in_channels=d_model,
            out_channels=c_out,
            kernel_size=kernel_size_head,
            padding=kernel_size_head // 2,
            padding_mode="replicate",
        )

        # ============ Initialize Weights ============#
        self.initialize_weights()

    def initialize_weights(self):
        """Initialize nn.Linear and nn.LayerNorm weights."""
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def freeze_params(self, model_part, rq_grad=False):
        """Utility to freeze/unfreeze parameters in a given model part."""
        for _, child in model_part.named_children():
            for param in child.parameters():
                param.requires_grad = rq_grad
            self.freeze_params(child)

    def forward(self, x) -> torch.Tensor:

        # === 1. Separate input channels ===
        encoding = x[:, 1:, :]
        x = x[:, :1, :]

        # === 2. Calculate statistics for TokenStats ===
        inst_mean = torch.mean(
            x, dim=-1, keepdim=True
        ).detach()

        inst_std = torch.sqrt(
            torch.var(
                x, dim=-1, keepdim=True, unbiased=False
            ) + 1e-6
        ).detach()

        # No instance normalization!
        # Keep x in its original dataset-scaled form.

        # === 3. Embedding ===
        x = self.EmbedBlock(x)

        encoding = self.ProjEmbedding(encoding)

        x = torch.cat(
            [x, encoding], dim=1
        ).permute(0, 2, 1)

        # === 4. TokenStats ===
        stats_token = self.ProjStats1(
            torch.cat(
                [inst_mean, inst_std], dim=1
            ).permute(0, 2, 1)
        )

        x = torch.cat(
            [x, stats_token], dim=1
        )

        # === 5. Transformer Encoder ===
        x = self.EncoderBlock(x)

        # Remove stats token
        x = x[:, :-1, :]

        # === 6. Output Head ===
        x = x.permute(0, 2, 1)

        x = self.DownstreamTaskHead(x)

        # No reverse instance normalization!
        return x
