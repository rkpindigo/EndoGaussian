#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import numpy as np
import torch
import torch.nn.functional as F
from torch.autograd import Variable
from math import exp


def TV_loss(x, edge_mask=None):
    """Total-variation smoothness loss (mean abs gradient between adjacent pixels).

    edge_mask (optional): (edge_horiz, edge_vert) pair of boolean [H,W-1]/[H-1,W] tensors from
    compute_depth_edge_mask. True = "this pixel pair straddles a confirmed real depth
    discontinuity -- exclude it from the smoothness penalty." Without this, TV pulls a genuine
    occlusion boundary into a smooth ramp with nothing to push back (see
    compute_depth_edge_mask's docstring); this only matters at those specific pairs, so ordinary
    noise elsewhere is still smoothed as before.
    """
    B, C, H, W = x.shape
    grad_vert = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])    # [B,C,H-1,W]: row i vs row i+1
    grad_horiz = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])   # [B,C,H,W-1]: col j vs col j+1

    if edge_mask is None:
        return (grad_vert.sum() + grad_horiz.sum()) / (B * C * H * W)

    edge_horiz, edge_vert = edge_mask
    keep_vert = (~edge_vert).to(grad_vert.dtype).to(grad_vert.device).unsqueeze(0).unsqueeze(0)
    keep_horiz = (~edge_horiz).to(grad_horiz.dtype).to(grad_horiz.device).unsqueeze(0).unsqueeze(0)

    n = B * C * (keep_vert.sum() + keep_horiz.sum()).clamp(min=1)
    return ((grad_vert * keep_vert).sum() + (grad_horiz * keep_horiz).sum()) / n


def compute_depth_edge_mask(cameras, grad_threshold=0.02, consistency_threshold=0.6):
    """Flags pixel-adjacency pairs that sit on a depth discontinuity CONSISTENT across the whole
    training sequence -- i.e. likely a genuine occlusion boundary (two surfaces disconnected in
    3D) rather than one frame's stereo-matching noise (e.g. a mismatched patch/specular highlight
    producing a sharp but WRONG jump on what's actually one continuous surface).

    A single frame's raw depth gradient can't distinguish these -- both look identical as "two
    adjacent pixels, very different depth." Requiring the SAME screen-space location to show a
    large gradient across most of the sequence is the distinguishing signal: a real anatomical
    boundary stays put under a static camera, while a stereo-matching artifact tends to be
    frame-dependent (the specular highlight/texture that confused the matcher shifts slightly
    frame to frame even though the camera pose doesn't move). Deliberately NOT edge-detecting
    off a single reference frame, for the same reason compute_permanent_occluder_mask reduces
    over every frame rather than trusting any one of them.

    Each frame's depth is normalized by its own max ((depth / depth.max())) before taking
    gradients, matching the normalization train.py applies to rendered depth before computing
    depth_tvloss -- so grad_threshold is a relative (fraction-of-that-frame's-own-depth-range)
    threshold, not tied to absolute depth units.

    Pairs where either pixel is excluded by cam.mask (e.g. a tool/stent) or has GT depth == 0
    (a failed/invalid stereo-match pixel, which the depth-generation pipeline reserves 0 for) are
    never counted as evidence of a real edge -- both are artifacts of missing data, not geometry.

    Returns (edge_horiz, edge_vert): boolean CPU tensors shaped [H,W-1] / [H-1,W] -- True =
    confirmed real depth edge, for use as TV_loss's edge_mask.
    """
    votes_h = None
    votes_v = None
    n = 0
    for cam in cameras:
        d = cam.original_depth.detach().float().cpu().squeeze()
        if d.dim() != 2:
            raise ValueError(f"expected a single-channel [H,W] depth map, got shape {tuple(d.shape)}")
        valid = cam.mask.detach().cpu().squeeze().bool() & (d > 0)

        d = d / d.max().clamp(min=1e-6)
        grad_h = torch.abs(d[:, 1:] - d[:, :-1])   # [H, W-1]
        grad_v = torch.abs(d[1:, :] - d[:-1, :])   # [H-1, W]

        pair_valid_h = valid[:, 1:] & valid[:, :-1]
        pair_valid_v = valid[1:, :] & valid[:-1, :]

        is_edge_h = (grad_h > grad_threshold) & pair_valid_h
        is_edge_v = (grad_v > grad_threshold) & pair_valid_v

        if votes_h is None:
            votes_h = torch.zeros_like(grad_h)
            votes_v = torch.zeros_like(grad_v)
        votes_h += is_edge_h.float()
        votes_v += is_edge_v.float()
        n += 1

    edge_horiz = (votes_h / max(n, 1)) >= consistency_threshold
    edge_vert = (votes_v / max(n, 1)) >= consistency_threshold
    return edge_horiz, edge_vert


def lpips_loss(img1, img2, lpips_model, mask=None):
    """img1/img2 expected in [0,1] (normalize=True rescales internally to the [-1,1] LPIPS
    expects -- the previous unmasked call omitted this, silently feeding [0,1] images into a
    function that assumed [-1,1]).

    mask (optional): same (B,1,H,W) tensor/convention passed to l1_loss (1=included, 0=excluded).
    Requires lpips_model to have been constructed with spatial=True, so it returns a (B,1,H,W)
    per-pixel distance map instead of a single scalar. Averaging that map only over mask-valid
    locations mirrors l1_loss's own exclusion semantics -- without this, LPIPS pressures the
    model to reproduce masked-out ground truth (e.g. a tool the mask exists specifically to
    exclude), directly fighting the L1/depth losses that deliberately ignore that same region.
    """
    loss = lpips_model(img1, img2, normalize=True)
    if mask is not None:
        valid = mask != 0
        if valid.any():
            return loss[valid].mean()
        return loss.sum() * 0.0
    return loss.mean()

def l1_loss(network_output, gt, mask=None):
    loss = torch.abs((network_output - gt))
    if mask is not None:
        if mask.ndim == 4:
            mask = mask.repeat(1, network_output.shape[1], 1, 1)
        elif mask.ndim == 3:
            mask = mask.repeat(network_output.shape[1], 1, 1)
        else:
            raise ValueError('the dimension of mask should be either 3 or 4')
    
        try:
            loss = loss[mask!=0]
        except:
            print(loss.shape)
            print(mask.shape)
            print(loss.dtype)
            print(mask.dtype)
    return loss.mean()

def l2_loss(network_output, gt):
    return ((network_output - gt) ** 2).mean()

def anisotropy_loss(scales, ratio_threshold=3.0):
    """Penalizes "needle"-shaped Gaussians -- one axis MUCH longer than the other two -- which
    render as thin streaking artifacts, especially from oblique viewing angles, independent of
    depth/reconstruction quality entirely. `scales` is the REAL per-Gaussian world-space scale
    actually used for rendering (post scaling_activation, post deformation -- i.e.
    render_pkg["scales"] from gaussian_renderer.render(), not the raw static parameter, so this
    also catches needles the deformation network creates transiently at specific times, not just
    ones already present in the canonical/static shape).

    Deliberately does NOT penalize flat, disc/pancake-shaped Gaussians (one SMALL axis, two
    comparable LARGE axes) -- that's the normal, efficient, desired shape for a Gaussian fitting
    a locally-flat surface patch, and indiscriminately penalizing all anisotropy would fight the
    reconstruction itself. The distinguishing test: sort each Gaussian's 3 scale values ascending
    (s1 <= s2 <= s3) and look at s3/s2 (largest vs. middle) rather than s3/s1 (largest vs.
    smallest). A disc has s2 and s3 comparable (both large) regardless of how small s1 gets, so
    s3/s2 stays near 1; a needle specifically has s2 small along with s1, so s3/s2 is large. Only
    penalizes the excess beyond `ratio_threshold` (not any deviation from a 1:1 ratio), so mildly
    oblong (but not needle-degenerate) Gaussians are left alone.
    """
    sorted_scales, _ = torch.sort(scales, dim=1)
    ratio = sorted_scales[:, 2] / (sorted_scales[:, 1] + 1e-8)
    return torch.clamp(ratio - ratio_threshold, min=0).mean()

def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window

def ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(-3)
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)

def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)

