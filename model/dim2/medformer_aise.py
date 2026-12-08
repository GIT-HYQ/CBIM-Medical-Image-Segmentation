"""AISE-Net: MedFormer with a Differentiable Frangi Module (DFM),
an Anatomy-Aware Spatial Modulation (AASM) gate, and an interpretable
bottleneck (centerline heatmap H and radius map R).

Ablation-friendly: each piece is behind a flag, so the same file yields
  S0  plain MedFormer                    (baseline, model/dim2/medformer.py)
  S1  fixed-sigma Frangi + additive HGM  (model/dim2/medformer_hgpg.py)
  S2  DFM + additive HGM                 learnable_sigma=True, aasm=False
  S3  DFM + AASM                         learnable_sigma=True, aasm=True
  S4  DFM + AASM + bottleneck + L_bot    + use_bottleneck=True

Forward returns (logits, meta) where meta is a dict:
  'prior' : Frangi vesselness  [B,1,H,W]
  'H'     : centerline heatmap [B,1,H,W] (None without the bottleneck)
  'R'     : radius map          [B,1,H,W], normalised by RADIUS_SCALE px
  'aux'   : deep-supervision logits (None unless aux_loss)
Existing inference helpers take pred[0], so eval is drop-in.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import get_block
from .medformer_utils import down_block, up_block, inconv, SemanticMapFusion
from .FrangiFilter2d import FrangiFilter2d, FrangiFilter2dLearnable

RADIUS_SCALE = 32.0  # pixels; R is regressed in [0,1] = [0, 32] px


def _gaussian_kernel_2d(k=9, sigma=2.0):
    x = torch.arange(k, dtype=torch.float32) - (k - 1) / 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).view(1, 1, k, k)


class AASMGate(nn.Module):
    """Anatomy-Aware Spatial Modulation (Eq. 1).

    Estimates a centerline heatmap from the DFM prior, derives a soft
    distance response (blurred complement of the heatmap), and uses
    [prior, centerline, distance] to produce channel gates:
        F_hat = F * (1 + scale * G),  G = sigmoid(conv([P, H, D]))
    ``scale`` starts at 0 so a fresh AASM layer is an identity, which keeps
    S3's early training comparable to S2's.
    """

    def __init__(self, channels):
        super().__init__()
        self.cl_head = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 1, kernel_size=1),
        )
        self.gate = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.Sigmoid(),
        )
        self.scale = nn.Parameter(torch.zeros(1))
        self.register_buffer('blur', _gaussian_kernel_2d(9, 2.0))

    def forward(self, x, prior):
        h = torch.sigmoid(self.cl_head(prior))
        d = 1.0 - F.conv2d(h, self.blur, padding=4)
        g = self.gate(torch.cat([prior, h, d], dim=1))
        self.last_gate = g            # E2.4 deletion/insertion ordering
        return x * (1.0 + self.scale * g), h


class MedFormerAISE(nn.Module):
    def __init__(self, in_chan, num_classes, base_chan=32, map_size=8,
                 conv_block='BasicBlock', conv_num=(2, 1, 0, 0, 0, 1, 2, 2),
                 trans_num=(0, 1, 2, 2, 2, 1, 0, 0), num_heads=(1, 4, 8, 16, 8, 4, 1, 1),
                 fusion_depth=2, fusion_dim=512, fusion_heads=16, expansion=4,
                 attn_drop=0., proj_drop=0., proj_type='depthwise',
                 norm=nn.BatchNorm2d, act=nn.ReLU, aux_loss=False,
                 enable_guidance_lvl2=True, enable_guidance_lvl3=True,
                 learnable_sigma=True, freeze_sigma=False, aasm=True, use_bottleneck=True,
                 fixed_sigmas=(1., 3., 5., 7., 9.), **kwargs):
        super().__init__()
        if freeze_sigma:
            # Same module and initialisation as the learnable DFM (fixed_sigmas,
            # default K=5), with sigmas registered as a buffer: the
            # one-variable control for learnability (--fixed_sigma instead
            # swaps in the classic 9-scale Frangi, which confounds K).
            self.geometric_analyzer = FrangiFilter2dLearnable(
                sigmas=fixed_sigmas, learnable=False)
        elif learnable_sigma:
            self.geometric_analyzer = FrangiFilter2dLearnable(sigmas=fixed_sigmas)
        else:
            self.geometric_analyzer = FrangiFilter2d()
        self.enable_guidance_lvl2 = enable_guidance_lvl2
        self.enable_guidance_lvl3 = enable_guidance_lvl3
        self.use_aasm = aasm
        self.use_bottleneck = use_bottleneck
        self.aux_loss = aux_loss

        chan_num = [2 * base_chan, 4 * base_chan, 8 * base_chan, 16 * base_chan,
                    8 * base_chan, 4 * base_chan, 2 * base_chan, base_chan]
        dim_head = [chan_num[i] // num_heads[i] for i in range(8)]
        conv_block = get_block(conv_block)

        self.inc = inconv(in_chan + 1, base_chan, norm=norm, act=act)

        self.initHGM(norm, chan_num[0], chan_num[1])

        self.down1 = down_block(base_chan, chan_num[0], conv_num[0], trans_num[0], conv_block, norm=norm, act=act, map_generate=False)
        self.down2 = down_block(chan_num[0], chan_num[1], conv_num[1], trans_num[1], conv_block, heads=num_heads[1], dim_head=dim_head[1], expansion=expansion, attn_drop=attn_drop, proj_drop=proj_drop, map_size=map_size, proj_type=proj_type, norm=norm, act=act, map_generate=True)
        self.down3 = down_block(chan_num[1], chan_num[2], conv_num[2], trans_num[2], conv_block, heads=num_heads[2], dim_head=dim_head[2], expansion=expansion, attn_drop=attn_drop, proj_drop=proj_drop, map_size=map_size, proj_type=proj_type, norm=norm, act=act, map_generate=True)
        self.down4 = down_block(chan_num[2], chan_num[3], conv_num[3], trans_num[3], conv_block, heads=num_heads[3], dim_head=dim_head[3], expansion=expansion, attn_drop=attn_drop, proj_drop=proj_drop, map_size=map_size, proj_type=proj_type, norm=norm, act=act, map_generate=True)

        self.map_fusion = SemanticMapFusion(chan_num[1:4], fusion_dim, fusion_heads, depth=fusion_depth, norm=norm)

        self.up1 = up_block(chan_num[3], chan_num[4], conv_num[4], trans_num[4], conv_block, heads=num_heads[4], dim_head=dim_head[4], expansion=expansion, attn_drop=attn_drop, proj_drop=proj_drop, map_size=map_size, proj_type=proj_type, norm=norm, act=act, map_shortcut=True)
        self.up2 = up_block(chan_num[4], chan_num[5], conv_num[5], trans_num[5], conv_block, heads=num_heads[5], dim_head=dim_head[5], expansion=expansion, attn_drop=attn_drop, proj_drop=proj_drop, map_size=map_size, proj_type=proj_type, norm=norm, act=act, map_shortcut=True)
        self.up3 = up_block(chan_num[5], chan_num[6], conv_num[6], trans_num[6], conv_block, norm=norm, act=act, map_shortcut=False)
        self.up4 = up_block(chan_num[6], chan_num[7], conv_num[7], trans_num[7], conv_block, norm=norm, act=act, map_shortcut=False)

        self.outc = nn.Conv2d(chan_num[7], num_classes, kernel_size=1)
        if aux_loss:
            self.aux_out = nn.Conv2d(chan_num[5], num_classes, kernel_size=1)

        if use_bottleneck:
            # interpretable bottleneck on the deepest encoder feature (H/16)
            self.bottleneck = nn.Sequential(
                nn.Conv2d(chan_num[3], 128, kernel_size=3, padding=1),
                norm(128), act(inplace=True),
            )
            self.cl_out = nn.Conv2d(128, 1, kernel_size=1)
            self.r_out = nn.Conv2d(128, 1, kernel_size=1)
            nn.init.zeros_(self.cl_out.weight)
            nn.init.constant_(self.cl_out.bias, -2.0)   # H starts near 0.12
            nn.init.zeros_(self.r_out.weight)
            nn.init.constant_(self.r_out.bias, -2.0)    # R starts near 0.12*32 px
            # decoder receives (H, R) explicitly at three resolutions
            self.inj1 = nn.Sequential(nn.Conv2d(chan_num[4] + 2, chan_num[4], 1), norm(chan_num[4]), act(inplace=True))
            self.inj2 = nn.Sequential(nn.Conv2d(chan_num[5] + 2, chan_num[5], 1), norm(chan_num[5]), act(inplace=True))
            self.inj3 = nn.Sequential(nn.Conv2d(chan_num[6] + 2, chan_num[6], 1), norm(chan_num[6]), act(inplace=True))

    def initHGM(self, norm, chan_lvl2, chan_lvl3):
        if self.enable_guidance_lvl2:
            if self.use_aasm:
                self.hgm_lvl2 = AASMGate(chan_lvl2)
            else:
                self.hgm_lvl2 = nn.Sequential(nn.Conv2d(1, chan_lvl2, kernel_size=1), norm(chan_lvl2))
                self.alpha_lvl2 = nn.Parameter(torch.zeros(1))
        if self.enable_guidance_lvl3:
            if self.use_aasm:
                self.hgm_lvl3 = AASMGate(chan_lvl3)
            else:
                self.hgm_lvl3 = nn.Sequential(nn.Conv2d(1, chan_lvl3, kernel_size=1), norm(chan_lvl3))
                self.alpha_lvl3 = nn.Parameter(torch.zeros(1))

    def guidanceLevel2(self, prior, x1):
        if not self.enable_guidance_lvl2:
            return x1, None
        p = F.avg_pool2d(prior, kernel_size=2)
        if self.use_aasm:
            x1, h = self.hgm_lvl2(x1, p)
            return x1, h
        return x1 + self.alpha_lvl2 * self.hgm_lvl2(p), None

    def guidanceLevel3(self, prior, x2):
        if not self.enable_guidance_lvl3:
            return x2, None
        p = F.avg_pool2d(prior, kernel_size=4)
        if self.use_aasm:
            x2, h = self.hgm_lvl3(x2, p)
            return x2, h
        return x2 + self.alpha_lvl3 * self.hgm_lvl3(p), None

    def _inject(self, module, feat, H, R):
        z = torch.cat([
            feat,
            F.interpolate(H, size=feat.shape[-2:], mode='bilinear', align_corners=True),
            F.interpolate(R, size=feat.shape[-2:], mode='bilinear', align_corners=True),
        ], dim=1)
        return module(z)

    def forward(self, x):
        hw = x.shape[-2:]
        prior = self.geometric_analyzer(x)                       # [B,1,H,W]

        x0 = self.inc(torch.cat([x, prior], dim=1))
        x1, _ = self.down1(x0)
        x1, _ = self.guidanceLevel2(prior, x1)

        x2, map2 = self.down2(x1)
        x2, _ = self.guidanceLevel3(prior, x2)

        x3, map3 = self.down3(x2)
        x4, map4 = self.down4(x3)

        map_list = self.map_fusion([map2, map3, map4])

        H = R = None
        if self.use_bottleneck:
            b = self.bottleneck(x4)
            H = self.cl_out(b)                                   # logits at H/16
            R = torch.sigmoid(self.r_out(b))                     # [0,1] * RADIUS_SCALE px

        out, semantic_map = self.up1(x4, x3, map_list[2], map_list[1])
        if self.use_bottleneck:
            out = self._inject(self.inj1, out, H, R)
        out, semantic_map = self.up2(out, x2, semantic_map, map_list[0])
        if self.use_bottleneck:
            out = self._inject(self.inj2, out, H, R)

        aux = None
        if self.aux_loss:
            aux = F.interpolate(self.aux_out(out), size=hw, mode='bilinear', align_corners=True)

        out, semantic_map = self.up3(out, x1, semantic_map, None)
        if self.use_bottleneck:
            out = self._inject(self.inj3, out, H, R)
        out, semantic_map = self.up4(out, x0, semantic_map, None)
        self.last_semantic_map = semantic_map    # E2.4 baseline ordering

        logits = self.outc(out)

        H_logit = None
        if self.use_bottleneck:
            # keep the full-resolution logits for a numerically stable BCE
            H_logit = F.interpolate(H, size=hw, mode='bilinear', align_corners=True)
            H = torch.sigmoid(H_logit)
            R = F.interpolate(R, size=hw, mode='bilinear', align_corners=True)
        meta = {'prior': prior, 'H': H, 'R': R, 'aux': aux, 'H_logit': H_logit}
        return logits, meta
