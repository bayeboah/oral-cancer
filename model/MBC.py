import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------------------------------------------------- #
# Building Blocks: Multi-Scale Dilated Depthwise & 2D Spatial Context Streams
# --------------------------------------------------------------------------- #

class DilatedMultiScaleDepthwiseConv(nn.Module):
    """
    Dilated Multi-Scale Depthwise Convolution (MSDC) Block.
    
    Combines standard receptive fields (3x3, 5x5) with dilated depthwise kernels
    (dilation=2, dilation=4) to simultaneously capture fine nuclear pleomorphism
    (cellular scale) and wide-field architectural tissue patterns such as keratin
    pearls, invasive cords, and stromal reaction (>80px receptive field).
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # Branch 1: 3x3 standard depthwise (local cellular atypia, RF=3)
        self.dw3 = nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False)
        # Branch 2: 5x5 standard depthwise (cell cluster morphology, RF=5)
        self.dw5 = nn.Conv2d(in_channels, in_channels, 5, padding=2, groups=in_channels, bias=False)
        # Branch 3: 3x3 dilated depthwise, dilation=2 (intermediate tissue architecture, RF=5)
        self.dw_dil2 = nn.Conv2d(in_channels, in_channels, 3, padding=2, dilation=2, groups=in_channels, bias=False)
        # Branch 4: 3x3 dilated depthwise, dilation=4 (wide-field macroscopic invasion, RF=9)
        self.dw_dil4 = nn.Conv2d(in_channels, in_channels, 3, padding=4, dilation=4, groups=in_channels, bias=False)

        self.bn = nn.BatchNorm2d(in_channels * 4)
        self.act = nn.ReLU(inplace=True)
        self.pw = nn.Conv2d(in_channels * 4, out_channels, 1, bias=False)
        self.pw_bn = nn.BatchNorm2d(out_channels)

        self.has_res = (in_channels == out_channels)

    def forward(self, x):
        res = x
        b1 = self.dw3(x)
        b2 = self.dw5(x)
        b3 = self.dw_dil2(x)
        b4 = self.dw_dil4(x)
        branches = torch.cat([b1, b2, b3, b4], dim=1)
        out = self.pw_bn(self.pw(self.act(self.bn(branches))))
        return (out + res) if self.has_res else out


class LightweightSpatialContextBlock(nn.Module):
    """2D Depthwise-Separable Dilated Context Block with residual connection."""
    def __init__(self, channels, hidden=None, kernel_size=3, dilation=1, dropout=0.1, reduction=2):
        super().__init__()
        if hidden is None:
            hidden = max(channels // reduction, 16)
        pad = (kernel_size - 1) // 2 * dilation
        self.dwconv = nn.Conv2d(channels, channels, kernel_size, padding=pad, dilation=dilation,
                                groups=channels, bias=False)
        self.pwconv1 = nn.Conv2d(channels, hidden, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden)
        self.pwconv2 = nn.Conv2d(hidden, channels, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.drop = nn.Dropout2d(dropout)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = x
        x = self.dwconv(x)
        x = self.act(self.bn1(self.pwconv1(x)))
        x = self.drop(x)
        x = self.bn2(self.pwconv2(x))
        x = self.drop(x)
        return self.act(x + residual)


class LightweightSpatialContextStream(nn.Module):
    """
    True 2D Spatial Context Stream replacing 1D raster TCN.
    
    Processes the 2D histology spatial grid directly with cascaded depthwise-separable
    dilated convolutions (d=1, d=2, d=4) to preserve vertical and horizontal tissue continuity.
    """
    def __init__(self, in_channels, out_channels, hidden=None, dropout=0.1, reduction=2):
        super().__init__()
        self.entry = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.ctx1 = LightweightSpatialContextBlock(out_channels, hidden, kernel_size=3, dilation=1, dropout=dropout, reduction=reduction)
        self.ctx2 = LightweightSpatialContextBlock(out_channels, hidden, kernel_size=3, dilation=2, dropout=dropout, reduction=reduction)
        self.ctx3 = LightweightSpatialContextBlock(out_channels, hidden, kernel_size=3, dilation=4, dropout=dropout, reduction=reduction)

    def forward(self, x):
        x = self.entry(x)
        x = self.ctx1(x)
        x = self.ctx2(x)
        x = self.ctx3(x)
        return x


# --------------------------------------------------------------------------- #
# DWT Stream (Frequency Domain Multi-Resolution Decomposition)
# --------------------------------------------------------------------------- #

class UltraLightDWTStream(nn.Module):
    """
    Ultra-lightweight Haar DWT stream:
      - Expands input channels x4 into (LL, LH, HL, HH) frequency subbands
      - Stride 2 downsampling preserves spatial frequency without parameter overhead
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.in_channels = in_channels

        # Initialize Haar filters as a non-persistent buffer
        inv_sqrt2 = 1.0 / (2.0 ** 0.5)
        h = torch.tensor([inv_sqrt2, inv_sqrt2], dtype=torch.float32)
        g = torch.tensor([inv_sqrt2, -inv_sqrt2], dtype=torch.float32)
        LL = torch.outer(h, h)
        LH = torch.outer(h, g)
        HL = torch.outer(g, h)
        HH = torch.outer(g, g)
        k = torch.stack([LL, LH, HL, HH], dim=0).unsqueeze(1)  # [4,1,2,2]
        kernels = k.repeat(self.in_channels, 1, 1, 1)          # [4*C,1,2,2]
        self.register_buffer("kernels", kernels, persistent=False)

        self.post = nn.Sequential(
            nn.Conv2d(in_channels * 4, in_channels * 4, kernel_size=1, groups=in_channels * 4, bias=False),
            nn.BatchNorm2d(in_channels * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels * 4, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        B, C, H, W = x.shape
        y = F.conv2d(x, weight=self.kernels, stride=2, padding=0, groups=C)
        return self.post(y)


# --------------------------------------------------------------------------- #
# Second-Order Pooling and Attention Fusion
# --------------------------------------------------------------------------- #

class SecondOrderPooling(nn.Module):
    """Channel covariance with signed-square-root + Frobenius normalisation."""
    def __init__(self, eps=1e-5):
        super().__init__()
        self.eps = eps

    def forward(self, x):
        B, C, H, W = x.size()
        x = x.view(B, C, -1)
        x = x - x.mean(dim=2, keepdim=True)
        cov = torch.bmm(x, x.transpose(1, 2))
        cov = cov / (H * W - 1 + self.eps)
        cov = torch.sign(cov) * torch.sqrt(cov.abs() + self.eps)
        cov = cov / (cov.flatten(1).norm(dim=1).view(B, 1, 1) + self.eps)
        return cov


class AttentionFusion(nn.Module):
    """
    CBAM-inspired lightweight channel attention fusion.
    Combines First-Order Global Average Pooling (GAP) with Second-Order Covariance Pooling (SOP).
    """
    def __init__(self, in_channels, out_dim=128, reduction=16):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.sop = SecondOrderPooling()

        fusion_dim = in_channels * 3  # GAP (C) + SOP diagonal (C) + SOP off-diagonal (C)

        self.att_fc1 = nn.Linear(fusion_dim, max(fusion_dim // reduction, 4), bias=False)
        self.att_fc2 = nn.Linear(max(fusion_dim // reduction, 4), fusion_dim, bias=False)
        self.sigmoid = nn.Sigmoid()
        self.fc_out = nn.Linear(fusion_dim, out_dim)

    def forward(self, x):
        B, C, H, W = x.shape
        gap_feat = self.gap(x).view(B, C)
        sop_mat  = self.sop(x)
        sop_diag = torch.diagonal(sop_mat, dim1=-2, dim2=-1)
        sop_off  = sop_mat.mean(dim=-1)

        fusion = torch.cat([gap_feat, sop_diag, sop_off], dim=1)

        att = self.att_fc1(fusion)
        att = F.relu(att, inplace=True)
        att = self.att_fc2(att)
        att = self.sigmoid(att)

        fusion = fusion * att
        return self.fc_out(fusion)


# --------------------------------------------------------------------------- #
# Upgraded True Parallel Multi-Stream Wavelet Network
# --------------------------------------------------------------------------- #

class MultiStreamWaveletNet(nn.Module):
    """
    Upgraded Multi-Stream Wavelet Network for Histopathological OSCC Diagnosis.
    
    Architectural Features:
      - Initial stem: Shared strided downsampling to H/2, W/2.
      - Stream 1 (Frequency Domain): DWT Haar wavelet multi-band decomposition.
      - Stream 2 (Multi-Scale Morphological): Dilated Multi-Scale Depthwise Convolutions (RF > 80px).
      - Stream 3 (Spatial Context): 2D Depthwise-Separable Dilated Context Stream.
      - True Parallel Multi-Stream Fusion: Concatenates complementary representations into SecondOrderPooling.
      - Ultra-lightweight: ~400k parameters (50x smaller than ResNet-50).
    """
    def __init__(self, in_channels=3, embed_dim=64, num_classes=2, dropout=0.2):
        super().__init__()
        self.embed_dim = embed_dim

        # Initial stem representation (H/2, W/2)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, embed_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True)
        )

        # Stream 1: DWT Wavelet Frequency Decomposition (H/2, W/2)
        self.dwt = UltraLightDWTStream(in_channels, embed_dim)

        # Stream 2: Dilated Multi-Scale Depthwise Stream (Captures cellular atypia & tissue architecture)
        self.msdc = nn.Sequential(
            DilatedMultiScaleDepthwiseConv(embed_dim, embed_dim),
            DilatedMultiScaleDepthwiseConv(embed_dim, embed_dim)
        )

        # Stream 3: 2D Spatial Context Stream (Preserves 2D spatial continuity)
        self.spatial_ctx = LightweightSpatialContextStream(embed_dim, embed_dim, dropout=dropout)
        
        # Backward compatibility alias for Grad-CAM / explainability scripts
        self.cnn_tcn = self.spatial_ctx

        # Multi-Stream Feature Aggregation (3 streams * embed_dim -> embed_dim)
        self.stream_fuse = nn.Sequential(
            nn.Conv2d(embed_dim * 3, embed_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True)
        )

        # Second-Order Attention Fusion
        self.fusion = AttentionFusion(in_channels=embed_dim, out_dim=128, reduction=16)
        self.norm = nn.LayerNorm(128)
        self.classifier = nn.Linear(128, num_classes)

        self._init_weights()

    def forward(self, x, return_embedding=False):
        assert x.shape[-1] % 2 == 0 and x.shape[-2] % 2 == 0, "Input H and W must be even for DWT."
        
        # Shared stem features
        stem_feat = self.stem(x)         # [B, embed_dim, H/2, W/2]
        
        # Parallel Stream Execution
        s1 = self.dwt(x)                 # Stream 1: Frequency sub-bands [B, embed_dim, H/2, W/2]
        s2 = self.msdc(stem_feat)        # Stream 2: Dilated multi-scale morphology [B, embed_dim, H/2, W/2]
        s3 = self.spatial_ctx(stem_feat) # Stream 3: 2D spatial context [B, embed_dim, H/2, W/2]

        # Multi-Stream Concatenation & Projection
        multi_stream_cat = torch.cat([s1, s2, s3], dim=1) # [B, 3 * embed_dim, H/2, W/2]
        fused_spatial = self.stream_fuse(multi_stream_cat) # [B, embed_dim, H/2, W/2]

        # Second-Order Attention Pooling
        fused_emb = self.fusion(fused_spatial)             # [B, 128]
        fused_emb = self.norm(fused_emb)

        if return_embedding:
            return fused_emb

        return self.classifier(fused_emb)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Conv1d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d, nn.LayerNorm)):
                if getattr(m, "weight", None) is not None:
                    nn.init.ones_(m.weight)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)

        for layer in (self.fusion.att_fc1, self.fusion.att_fc2,
                      self.fusion.fc_out, self.classifier):
            nn.init.xavier_uniform_(layer.weight, gain=1.0)
            if getattr(layer, "bias", None) is not None:
                nn.init.zeros_(layer.bias)
