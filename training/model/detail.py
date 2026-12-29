"""One label per source image; shared encoder and attention over local views."""
import torch
from torch import nn
from .MBC import MultiStreamWaveletNet
from detail_protocol import PATCH_COUNT


class WholeImageDetailNet(nn.Module):
    def __init__(self, arm, in_channels=3, num_classes=2, embed_dim=128, dropout=.2):
        super().__init__()
        if arm not in ('GLOBAL','DETAIL'):
            raise ValueError('Unknown detail arm')
        self.arm=arm
        self.encoder=MultiStreamWaveletNet(in_channels,embed_dim,num_classes,dropout)
        self.classifier=self.encoder.classifier
        self.encoder.classifier=nn.Identity()
        if arm=='DETAIL':
            self.patch_attention=nn.Sequential(nn.Linear(128,64),nn.Tanh(),nn.Linear(64,1))
            self.combine=nn.Sequential(nn.Linear(256,128),nn.LayerNorm(128),nn.ReLU(),nn.Dropout(dropout))

    def forward(self,images,return_embedding=False):
        expected=1+PATCH_COUNT if self.arm=='DETAIL' else 1
        if images.ndim!=5 or images.shape[1]!=expected:
            raise ValueError(f'{self.arm} requires B x {expected} x C x H x W image bags')
        batch,views,channels,h,w=images.shape
        features=self.encoder(images.reshape(batch*views,channels,h,w),return_embedding=True).reshape(batch,views,128)
        embedding=features[:,0]
        if self.arm=='DETAIL':
            patches=features[:,1:]
            weights=torch.softmax(self.patch_attention(patches),dim=1)
            pooled=(weights*patches).sum(dim=1)
            embedding=self.combine(torch.cat([embedding,pooled],dim=1))
        return embedding if return_embedding else self.classifier(embedding)
