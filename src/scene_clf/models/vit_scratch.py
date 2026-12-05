
import torch
from torch import nn
from .base import ImageClassifier


class PatchEmbedding(nn.Module):
    def __init__(
        self,
        image_size=224,
        patch_size=16,
        in_channels=3,
        embedding_dim=192,
    ):
        super().__init__()

        self.num_patches = (image_size // patch_size) ** 2

        self.projection = nn.Conv2d(
            in_channels,
            embedding_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x):
        x = self.projection(x)
        x = x.flatten(2)
        x = x.transpose(1, 2)

        return x


class AddPositionEmbedding(nn.Module):
    def __init__(self, num_patches=196, embedding_dim=192):
        super().__init__()

        self.cls_token = nn.Parameter(
            torch.zeros(1, 1, embedding_dim)
        )

        self.pos_embedding = nn.Parameter(
            torch.zeros(1, num_patches + 1, embedding_dim)
        )

        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        batch_size = x.shape[0]
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)

        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embedding

        return self.dropout(x)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embedding_dim=192, num_heads=4):
        super().__init__()

        assert embedding_dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.qkv = nn.Linear(embedding_dim, embedding_dim * 3)
        self.projection = nn.Linear(embedding_dim, embedding_dim)
        self.scale = self.head_dim ** -0.5

    def forward(self, x):
        batch_size, num_tokens, embedding_dim = x.shape

        qkv = self.qkv(x)
        qkv = qkv.reshape(
            batch_size,
            num_tokens,
            3,
            self.num_heads,
            self.head_dim
        )

        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attention = (q @ k.transpose(-2, -1)) * self.scale
        attention = attention.softmax(dim=-1)

        output = attention @ v
        output = output.transpose(1, 2)
        output = output.reshape(batch_size, num_tokens, embedding_dim)
        output = self.projection(output)

        return output



class TransformerEncoderBlock(nn.Module):
    def __init__(
        self,
        embedding_dim=192,
        num_heads=4,
        mlp_dim=768,
        dropout=0.1,
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(embedding_dim)

        self.attention = MultiHeadSelfAttention(
            embedding_dim=embedding_dim,
            num_heads=num_heads,
        )

        self.norm2 = nn.LayerNorm(embedding_dim)

        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embedding_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.mlp(self.norm2(x))

        return x


class ViTScratch(ImageClassifier):
    def __init__(
        self,
        num_classes=11,
        image_size=224,
        patch_size=16,
        embedding_dim=192,
        num_heads=4,
        depth=4,
        mlp_dim=768,
        dropout=0.1,
    ):
        super().__init__(num_classes)

        self.patch_embedding = PatchEmbedding(
            image_size=image_size,
            patch_size=patch_size,
            embedding_dim=embedding_dim,
        )

        num_patches = (image_size // patch_size) ** 2

        self.position_embedding = AddPositionEmbedding(
            num_patches=num_patches,
            embedding_dim=embedding_dim,
        )

        self.encoder_blocks = nn.Sequential(
            *[
                TransformerEncoderBlock(
                    embedding_dim=embedding_dim,
                    num_heads=num_heads,
                    mlp_dim=mlp_dim,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )

        self.norm = nn.LayerNorm(embedding_dim)
        self.head = nn.Linear(embedding_dim, num_classes)
        self._init_weights()

    def forward(self, x):
        x = self.patch_embedding(x)
        x = self.position_embedding(x)
        x = self.encoder_blocks(x)
        x = self.norm(x)

        cls_token = x[:, 0]
        output = self.head(cls_token)

        return output

    def _init_weights(self):
        nn.init.trunc_normal_(self.position_embedding.pos_embedding, std=0.02)
        nn.init.trunc_normal_(self.position_embedding.cls_token, std=0.02)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)

                if m.bias is not None:
                    nn.init.zeros_(m.bias)