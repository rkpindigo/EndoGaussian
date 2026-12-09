"""
Matrix-free preconditioned Gauss-Newton/PCG optimizer for EndoGaussian's coarse stage.

Implements, for the 6 explicit per-Gaussian parameter tensors on a single fixed reference
frame, one step of

    (J^T J + lam*K) delta = J^T r - lam*K*theta

solved via matrix-free preconditioned conjugate gradient, where J is the rendering Jacobian,
K a spatial-stiffness graph Laplacian coupling neighboring Gaussians' positions, r the
(mask-zeroed) photometric residual. See assets/compressionAlgStatement.pdf for the original
algorithm statement and /home/rpatro/.claude/plans/scalable-crafting-wreath.md for the full
design rationale and the two codebase constraints that shape this implementation:

- The CUDA rasterizer's backward pass (submodules/depth-diff-gaussian-rasterization) is a
  raw, non-autograd-traceable call, so a second backward pass through it (true
  double-backward, needed for an exact J^T J v) is not available, and the custom
  torch.autograd.Function never implements a `jvp` rule either (no forward-mode AD). `Jv` is
  therefore approximated via a finite-difference directional derivative (one or two
  forward-only renders); `J^T(Jv)` then uses one ordinary, fully-supported backward pass with
  `Jv` as `grad_outputs` -- a standard Hessian-free/truncated-Newton substitution.
- `simple-knn` (submodules/simple-knn) only ever returns a scalar mean-of-3-distances per
  point, never neighbor indices, so the stiffness graph K is built with scipy.spatial.cKDTree
  instead (already a proven pattern elsewhere in this repo, e.g. overlay_tracks.py).

IMPORTANT correctness note on the finite-difference step size: `Jv` must be estimated using a
SINGLE global scalar step h applied uniformly to the whole flattened direction `v` (not a
separate h per parameter group). Perturbing by diag(h_group)*v and taking one combined finite
difference would estimate `J*(diag(h_group)*v)`, which is NOT `Jv` unless every group's h is
equal -- it would silently solve a reweighted system instead of the intended normal equations.
A single global h (computed from the global norms of theta and v, the textbook formula for
directional-derivative finite differences) avoids this bias; v itself comes from preconditioned
CG, whose preconditioner already roughly equalizes each parameter group's effective curvature
scale, so a single global h is well-justified, not just a simplification.

CORRECTION (found debugging a real P204 run, not the synthetic test): the above justification
for a single global h ("the preconditioner already roughly equalizes scale") undersold a
separate problem -- the existing Jacobi preconditioner is per-ELEMENT, estimated from only a
handful of noisy Hutchinson probes, and never touches how the GLOBAL vector norms themselves
(mixing all 6 groups' raw, differently-united values together) are computed. On a real
30,000-Gaussian scene, those norms were dominated by whichever group happened to have the
largest raw magnitude (scaling/opacity logits drift far from O(1) after 100+ un-clamped Adam
iterations), which fed back into both the FD step size and PCG's own p/r recurrence and caused
the CG search direction's norm to explode by >10 orders of magnitude within a single 30-iteration
solve -- a classic floating-point CG breakdown signature. Fixed by nondimensionalizing: each of
the 6 groups is rescaled by its own RMS magnitude (`group_scales`/`scale_flat`) before any CG
math runs, so no group's raw units can dominate the shared vector norms; all CG/PCG machinery
below operates in this "tilde" (rescaled) space, converting to physical units only when calling
apply_JTJ/K_apply_flat (unchanged, still physical) and when writing the final accepted delta back
into the real Gaussian tensors.

SUPERSEDED for `gn_fd_mode="jvp"` (see /home/rpatro/.claude/plans/scalable-crafting-wreath.md):
even with every FD-robustness fix above applied, real-scene line search still never accepted a
GN+PCG step, traced to central differences' catastrophic cancellation degrading `Jv`'s
signal-to-noise ratio precisely on the near-null directions CG probes later in a solve. Fixed at
the root by computing `Jv` EXACTLY via forward-mode AD through the CUDA rasterizer (new
`FORWARD::preprocessJVP`/`FORWARD::renderJVP` kernels in the depth-diff-gaussian-rasterization
submodule, exposed as `GaussianRasterizer.compute_jvp()`) instead of a finite difference. The 3
activated parameter groups (scaling=exp, opacity=sigmoid, rotation=normalize) are chain-ruled in
plain PyTorch via `torch.autograd.functional.jvp` on GaussianModel's own activation functions
(ordinary, already-autograd-traceable ops -- no CUDA needed there); only the rasterizer itself
(the one piece with no existing `jvp` rule) needed new kernels. `"central"`/`"forward"` FD modes
are kept intact for A/B comparison and as a fallback.
"""

import time as _time

import numpy as np
import torch
from scipy.spatial import cKDTree

from gaussian_renderer import render

# Order matters: this is the flat theta vector's layout everywhere in this module. Names match
# the optimizer param-group names set up in scene/gaussian_model.py::training_setup (needed to
# call replace_tensor_to_optimizer when applying the final step).
GROUP_SPECS = [
    ("xyz", "_xyz"),
    ("scaling", "_scaling"),
    ("rotation", "_rotation"),
    ("opacity", "_opacity"),
    ("f_dc", "_features_dc"),
    ("f_rest", "_features_rest"),
]

# Same bounds gaussian_renderer/__init__.py's fine-stage deformation path already clamps to
# (lines ~116-130 there). Coarse stage's render path aliases means3D/scales/rotations/opacity
# straight through with NO clamping at all, so ANY tensor this module perturbs or writes back
# -- finite-difference probes inside the CG loop, Hutchinson probes, and the final accepted
# step alike -- must be clamped before it's ever fed to render(), not just the final result.
# Without this, a single outlier component (which a MEAN photometric loss wouldn't visibly
# flag) can push raw log-scale to a value whose exp() creates a degenerate covariance that
# overflows the rasterizer's internal tile-assignment arithmetic -- this project has already
# hit and documented exactly this failure mode once before, for the deformation network.
_CLAMP_BOUNDS = {"xyz": 500.0, "scaling": 5.0, "rotation": 2.0, "opacity": 20.0}


def _clamp_candidate(tensors):
    return [t.clamp(-_CLAMP_BOUNDS[name], _CLAMP_BOUNDS[name]) if name in _CLAMP_BOUNDS else t
            for (name, _), t in zip(GROUP_SPECS, tensors)]


def _get_tensors(gaussians):
    return [getattr(gaussians, attr) for _, attr in GROUP_SPECS]


def _flatten(tensors):
    shapes = [t.shape for t in tensors]
    flat = torch.cat([t.reshape(-1) for t in tensors])
    return flat, shapes


def _unflatten(flat, shapes):
    out = []
    offset = 0
    for shape in shapes:
        n = 1
        for s in shape:
            n *= s
        out.append(flat[offset:offset + n].view(shape))
        offset += n
    return out


def _group_slices(shapes):
    slices = []
    offset = 0
    for shape in shapes:
        n = 1
        for s in shape:
            n *= s
        slices.append(slice(offset, offset + n))
        offset += n
    return slices


def _expand_mask(mask, channels):
    if mask.dim() == 3 and mask.shape[0] == 1:
        return mask.repeat(channels, 1, 1)
    return mask


def _activation_jvp(activation_fn, raw_value, raw_tangent):
    """JVP of a plain, already-autograd-traceable elementwise activation (exp/sigmoid/normalize)
    through torch.autograd.functional.jvp -- no CUDA needed here, only the rasterizer itself
    (gn_fd_mode="jvp") has no jvp rule of its own. See module docstring's "SUPERSEDED" note."""
    _, tangent_out = torch.autograd.functional.jvp(activation_fn, (raw_value,), (raw_tangent,))
    return tangent_out


def _render_only(gaussians, theta_tensors, viewpoint_cam, pipe, background):
    """Forward-only render with the 6 explicit tensors temporarily swapped to `theta_tensors`.

    Swaps the GaussianModel ATTRIBUTES (pointers), never the original Parameter tensors'
    `.data` in place -- the latter would bump those tensors' autograd version counters and
    break the retained graph (built once per outer GN step and reused across every CG
    iteration's backward call) with a "modified by an inplace operation" error, even though
    the values get restored afterward. Swapping attribute pointers leaves the original
    Parameter objects' storage completely untouched.
    """
    originals = [getattr(gaussians, attr) for _, attr in GROUP_SPECS]
    try:
        for (_, attr), t in zip(GROUP_SPECS, theta_tensors):
            setattr(gaussians, attr, t)
        with torch.no_grad():
            out = render(viewpoint_cam, gaussians, pipe, background, stage="coarse")["render"]
    finally:
        for (_, attr), orig in zip(GROUP_SPECS, originals):
            setattr(gaussians, attr, orig)
    return out


def build_stiffness_graph(xyz_tensor, k=8, sigma=None):
    """k-NN graph over Gaussian positions (scipy.spatial.cKDTree -- simple-knn's CUDA kernel
    can't be reused here since it only ever returns a scalar mean-of-3-distances, never
    neighbor indices). Returns edge index/weight tensors plus each node's weighted degree
    (diag(K), computed from both the query side AND the found-as-neighbor side, matching how
    apply_K below applies weight w to both endpoints of every edge).
    """
    xyz_np = xyz_tensor.detach().cpu().numpy()
    n = xyz_np.shape[0]
    k_eff = min(k + 1, n)
    tree = cKDTree(xyz_np)
    dists, idxs = tree.query(xyz_np, k=k_eff)  # column 0 is self (distance 0)
    i_idx = np.repeat(np.arange(n), k_eff - 1)
    j_idx = idxs[:, 1:].reshape(-1)
    d = dists[:, 1:].reshape(-1)
    if sigma is None:
        sigma = float(np.median(d)) + 1e-8
    w = np.exp(-(d ** 2) / (2 * sigma ** 2))

    device = xyz_tensor.device
    i_idx_t = torch.from_numpy(i_idx).long().to(device)
    j_idx_t = torch.from_numpy(j_idx).long().to(device)
    w_t = torch.from_numpy(w).float().to(device)
    deg = torch.zeros(n, device=device, dtype=torch.float32)
    deg.index_add_(0, i_idx_t, w_t)
    deg.index_add_(0, j_idx_t, w_t)
    return {"i_idx": i_idx_t, "j_idx": j_idx_t, "w": w_t, "deg": deg, "n": n}


def apply_K(v_xyz, graph):
    """Matrix-free K@v restricted to the xyz block: standard weighted graph-Laplacian action
    (Kv)_i = sum_{j in N(i)} w_ij*(v_i - v_j), via index_add_ (no torch_scatter/torch_geometric
    needed -- neither is installed in this repo's conda env)."""
    diff = v_xyz[graph["i_idx"]] - v_xyz[graph["j_idx"]]
    weighted = graph["w"][:, None] * diff
    Kv = torch.zeros_like(v_xyz)
    Kv.index_add_(0, graph["i_idx"], weighted)
    Kv.index_add_(0, graph["j_idx"], -weighted)
    return Kv


def diag_K(graph, dim=3):
    return graph["deg"][:, None].repeat(1, dim)


def pcg_solve(apply_A, b, M_inv, max_iter=30, tol=1e-3):
    """Textbook preconditioned conjugate gradient (Shewchuk-style) on a flat vector, given a
    matrix-free `apply_A(v) -> A@v` and a diagonal (Jacobi) preconditioner `M_inv`.

    Breakdown is detected via a RELATIVE curvature check (Rayleigh quotient p^T A p / (|p| |Ap|)
    close to zero, or negative) rather than an absolute `|p^T A p|` threshold. `A` here is
    finite-difference-approximated (see module docstring), and its accuracy degrades precisely
    on the near-null/small-curvature directions CG tends to probe later in a solve, to the point
    where FD noise can make the estimated `p^T A p` spuriously tiny or even negative (the true A
    is PSD, so a measured negative curvature is itself evidence the estimate has crossed into
    noise). An absolute threshold can't tell that apart from a direction that's just legitimately
    well-scaled; a relative one can, and is what stops CG from taking a corrupting step built on
    an unreliable curvature estimate instead of running the full iteration budget on it.

    Returns the BEST iterate seen (lowest relative residual at ANY point in the solve), not
    whichever `x` the loop happens to end on. Confirmed on real P204 runs: even with the
    breakdown check above, `rel_res` is not guaranteed to decrease monotonically (FD noise can
    make it climb for several iterations in a row without ever tripping the breakdown
    condition), so the final iterate can be a worse answer than one CG already found partway
    through. Comparing every iterate against the trivial `x=0` guess (rel_res=1.0) as the floor
    also means a solve that never improves on doing nothing returns a safe no-op instead of a
    corrupted update.
    """
    x = torch.zeros_like(b)
    r = b.clone()
    z = M_inv * r
    p = z.clone()
    rz_old = torch.dot(r, z)
    b_norm = b.norm().clamp_min(1e-20)
    history = []
    best_rel_res = 1.0
    best_x = x.clone()
    for it in range(max_iter):
        Ap = apply_A(p)
        pAp = torch.dot(p, Ap)
        denom = (p.norm() * Ap.norm()).clamp_min(1e-30)
        rayleigh = (pAp / denom).item()
        if pAp.item() <= 0.0 or abs(rayleigh) < 1e-6:
            break
        alpha = rz_old / pAp
        x = x + alpha * p
        r = r - alpha * Ap
        rel_res = (r.norm() / b_norm).item()
        history.append(rel_res)
        if rel_res < best_rel_res:
            best_rel_res = rel_res
            best_x = x.clone()
        if rel_res < tol:
            break
        z = M_inv * r
        rz_new = torch.dot(r, z)
        beta = rz_new / rz_old
        p = z + beta * p
        rz_old = rz_new
    return best_x, history, best_rel_res


def gauss_newton_step(gaussians, viewpoint_cam, gt_image, mask, pipe, background, opt, iteration=0):
    """One full GN+PCG correction step on the 6 explicit per-Gaussian parameters, using
    `viewpoint_cam`/`gt_image`/`mask` as the single reference view (coarse stage's fixed
    reference frame). Mutates `gaussians` in place on acceptance; returns a diagnostics dict.

    `iteration` is only used to throttle the per-call DIAG print statements (every 1000
    training iterations) -- with gn_interval now as low as 20, printing on every GN+PCG call
    would otherwise flood the log; the underlying torch.cuda.synchronize() calls that pin down
    WHERE a CUDA error surfaces are left unconditional, only the print()s are gated.
    """
    t0 = _time.time()
    verbose = (iteration % 1000 == 0)
    explicit_params = _get_tensors(gaussians)
    _, shapes = _flatten([p.detach() for p in explicit_params])
    slices = _group_slices(shapes)
    xyz_slice = slices[0]

    mask_c = _expand_mask(mask, gt_image.shape[0])

    # RHS: b = J^T r - lam*K*theta. retain_graph=True so this one forward pass's graph is
    # reused for every subsequent J^T(Jv) call in this outer step (Hutchinson probes + PCG).
    # `rasterizer` is only used by gn_fd_mode="jvp" (its compute_jvp() reuses THIS call's
    # geom/binning/image buffers for every subsequent exact-Jv call this outer step).
    render_out = render(viewpoint_cam, gaussians, pipe, background, stage="coarse")
    rendered = render_out["render"]
    rasterizer = render_out["rasterizer"]
    r = (rendered - gt_image) * mask_c

    JTr = torch.autograd.grad(rendered, explicit_params, grad_outputs=r,
                               retain_graph=True, allow_unused=True)
    JTr = [g if g is not None else torch.zeros_like(p) for g, p in zip(JTr, explicit_params)]
    JTr_flat, _ = _flatten(JTr)

    graph = build_stiffness_graph(gaussians.get_xyz, k=opt.gn_k_neighbors, sigma=opt.gn_sigma)
    theta_flat, _ = _flatten([p.detach() for p in explicit_params])

    def K_apply_flat(v_flat):
        out = torch.zeros_like(v_flat)
        out[xyz_slice] = apply_K(v_flat[xyz_slice].view(-1, 3), graph).reshape(-1)
        return out

    # Gauss-Newton normal equations: minimizing |r+J*delta|^2 + (lam/2)*(theta+delta)^T K
    # (theta+delta) gives (J^T J + lam*K)*delta = -(J^T r + lam*K*theta) = -J^T r - lam*K*theta.
    # BOTH terms need the minus sign -- a prior version of this line had `+JTr_flat`, which
    # silently solved for roughly the ASCENT direction on the data-fit term (only partially
    # masked by the K/ridge damping terms acting on the LHS), and is the real reason the line
    # search never accepted a step at any alpha, independent of the FD-vs-JVP Jv question.
    b = -JTr_flat - opt.gn_lambda * K_apply_flat(theta_flat)

    eps_machine = torch.finfo(explicit_params[0].dtype).eps
    central = (opt.gn_fd_mode == "central")
    fd_const = eps_machine ** (1.0 / 3.0) if central else eps_machine ** 0.5
    detached_params = [p.detach() for p in explicit_params]

    # Per-group rescaling (nondimensionalization), S = diag(scale_flat), one scalar RMS-based
    # value per of the 6 groups broadcast across that group's elements. Confirmed on a real
    # P204 run to be necessary: without it, a single global vector norm taken over the raw,
    # mixed-unit concatenation of all 6 groups (xyz in scene units, log-space scaling, raw
    # quaternion, logit opacity, SH color) can be dominated by whichever group happens to carry
    # the largest raw magnitude (e.g. scaling/opacity logits after 100+ un-clamped Adam steps),
    # which destabilizes both the finite-difference h formula and PCG's own p/r recurrence --
    # observed there as the CG search direction's norm exploding by >10 orders of magnitude
    # within a single 30-iteration solve. All CG math below runs in the nondimensionalized
    # ("tilde") space Theta_tilde = Theta/S; apply_JTJ/K_apply_flat (above) are UNCHANGED and
    # still operate in physical units -- tilde-space wrappers convert v_tilde -> v_phys = S*v_tilde
    # before calling them, then convert the physical result back with another S (since, with S
    # diagonal, J_tilde = J*S means J_tilde^T(.) = S*J_phys^T(.), and K_tilde = S*K*S similarly).
    # The final accepted delta is converted back to physical units (delta_phys = S*delta_tilde)
    # before the existing line-search/apply code (which was never touched) uses it.
    group_scales = []
    scale_parts = []
    for p, shape in zip(detached_params, shapes):
        n = p.numel()
        s = (p.norm() / max(n, 1) ** 0.5).clamp_min(1e-2)
        group_scales.append(s.item())
        scale_parts.append(s.expand(n))
    scale_flat = torch.cat(scale_parts)

    use_jvp = (opt.gn_fd_mode == "jvp")

    diag_trace = []  # one dict per physical apply_JTJ call this outer step -- used to find
    # exactly which CG iteration the finite-difference Jv estimate goes numerically unstable
    # (not applicable to gn_fd_mode="jvp", which is exact -- "h" is logged as 0 there).

    def apply_JTJ(v_flat):
        v_norm = v_flat.norm().clamp_min(1e-12)
        v_tensors = _unflatten(v_flat, shapes)

        if use_jvp:
            # Exact Jv via forward-mode AD -- see module docstring's "SUPERSEDED" note and
            # /home/rpatro/.claude/plans/scalable-crafting-wreath.md. The rasterizer itself has
            # no jvp rule (new FORWARD::preprocessJVP/renderJVP kernels, exposed as
            # GaussianRasterizer.compute_jvp()); the 3 activated groups' own activation
            # functions (plain, already-autograd-traceable ops) are chain-ruled in Python.
            d_xyz, d_scaling_raw, d_rotation_raw, d_opacity_raw, d_fdc, d_frest = v_tensors
            d_scaling = _activation_jvp(gaussians.scaling_activation, detached_params[1], d_scaling_raw)
            d_rotation = _activation_jvp(gaussians.rotation_activation, detached_params[2], d_rotation_raw)
            d_opacity = _activation_jvp(gaussians.opacity_activation, detached_params[3], d_opacity_raw)
            d_shs = torch.cat([d_fdc, d_frest], dim=1)  # matches GaussianModel.get_features' cat(dim=1)
            Jv_raw, _ = rasterizer.compute_jvp(d_means3D=d_xyz, d_opacities=d_opacity,
                                                d_scales=d_scaling, d_rotations=d_rotation,
                                                d_shs=d_shs)
            torch.cuda.synchronize()
            if verbose:
                print(f"  DIAG apply_JTJ call #{len(diag_trace)}: Jv_raw isnan={torch.isnan(Jv_raw).any().item()} "
                      f"isinf={torch.isinf(Jv_raw).any().item()} norm={Jv_raw.norm().item():.4g}")
            Jv_img = Jv_raw * mask_c
            h = torch.zeros((), device=v_flat.device)
        else:
            # Single GLOBAL h -- see module docstring for why this must not be computed per
            # group. v_flat here is always PHYSICAL units (apply_JTJ_tilde converts before
            # calling this).
            h = fd_const * (1.0 + theta_flat.norm()) / v_norm
            plus_tensors = _clamp_candidate([t + h * v_t for t, v_t in zip(detached_params, v_tensors)])
            r_plus = _render_only(gaussians, plus_tensors, viewpoint_cam, pipe, background)
            if central:
                minus_tensors = _clamp_candidate([t - h * v_t for t, v_t in zip(detached_params, v_tensors)])
                r_minus = _render_only(gaussians, minus_tensors, viewpoint_cam, pipe, background)
                Jv_img = ((r_plus - r_minus) * mask_c) / (2.0 * h)
            else:
                Jv_img = ((r_plus - rendered.detach()) * mask_c) / h

        JTJv = torch.autograd.grad(rendered, explicit_params, grad_outputs=Jv_img,
                                    retain_graph=True, allow_unused=True)
        JTJv = [g if g is not None else torch.zeros_like(p) for g, p in zip(JTJv, explicit_params)]
        flat, _ = _flatten(JTJv)
        diag_trace.append({
            "h": h.item(), "v_norm": v_norm.item(),
            "Jv_img_norm": Jv_img.norm().item(), "JTJv_norm": flat.norm().item(),
        })
        return flat

    def apply_JTJ_tilde(v_tilde):
        v_phys = scale_flat * v_tilde
        out_phys = apply_JTJ(v_phys)
        diag_trace[-1]["v_tilde_norm"] = v_tilde.norm().item()
        return scale_flat * out_phys

    def apply_A_tilde(v_tilde):
        v_phys = scale_flat * v_tilde
        Kv_phys = K_apply_flat(v_phys)
        # gn_lambda_ridge*I (uniform, all 6 groups) is classic Levenberg-Marquardt step
        # damping -- distinct from the gn_lambda*K term above, which is a spatial-smoothness
        # PRIOR that only touches xyz (see arguments/__init__.py's gn_lambda_ridge comment for
        # why this is needed: without it, scaling/rotation/opacity/color have zero damping).
        return (apply_JTJ_tilde(v_tilde) + opt.gn_lambda * scale_flat * Kv_phys
                + opt.gn_lambda_ridge * v_tilde)

    b_tilde = scale_flat * b

    # Jacobi preconditioner (in tilde space): diag(K_tilde) = S^2 * diag(K) exact (conjugation
    # of a diagonal-scaling change of variables); diag(J_tilde^T J_tilde) via Hutchinson's
    # estimator (E[z (Mz)] = diag(M) for iid +-1 z) on apply_JTJ_tilde -- once per outer step,
    # not per CG iteration.
    n_total = theta_flat.numel()
    diag_jtj_tilde = torch.zeros_like(theta_flat)
    for _ in range(opt.gn_diag_probes):
        z = (torch.randint(0, 2, (n_total,), device=theta_flat.device, dtype=theta_flat.dtype) * 2 - 1)
        diag_jtj_tilde += z * apply_JTJ_tilde(z)
    diag_jtj_tilde /= max(opt.gn_diag_probes, 1)
    diag_k_flat = torch.zeros_like(theta_flat)
    diag_k_flat[xyz_slice] = diag_K(graph).reshape(-1)
    diag_k_tilde = (scale_flat ** 2) * diag_k_flat
    diag_A_tilde = diag_jtj_tilde.abs() + opt.gn_lambda * diag_k_tilde + opt.gn_lambda_ridge
    M_inv_tilde = 1.0 / diag_A_tilde.clamp_min(1e-8)

    delta_tilde, history, rel_res_best = pcg_solve(apply_A_tilde, b_tilde, M_inv_tilde,
                                                    max_iter=opt.gn_max_cg_iter, tol=opt.gn_cg_tol)
    delta = scale_flat * delta_tilde
    torch.cuda.synchronize()
    if verbose:
        print(f"  DIAG delta: isnan={torch.isnan(delta).any().item()} isinf={torch.isinf(delta).any().item()} "
              f"norm={delta.norm().item():.4g}")

    # Backtracking line search on step size only (not on gn_lambda, which keeps its
    # "stiffness" meaning separate from step-size damping): accept the first alpha that
    # actually reduces the real masked photometric loss on this same reference view. Every
    # candidate is clamped (module-level _clamp_candidate, see its definition for why).
    with torch.no_grad():
        base_loss = r.abs().mean().item()
    delta_tensors = _unflatten(delta, shapes)
    if verbose:
        for (name, _), d in zip(GROUP_SPECS, delta_tensors):
            if d.numel() > 0:
                print(f"  DIAG delta_tensors[{name}]: norm={d.norm().item():.4g} "
                      f"min={d.min().item():.4g} max={d.max().item():.4g}")
    accepted_alpha = 0.0
    accepted_tensors = None
    for alpha in (1.0, 0.5, 0.25, 0.125):
        trial_tensors = _clamp_candidate(
            [p + alpha * d for p, d in zip(detached_params, delta_tensors)])
        torch.cuda.synchronize()
        if verbose:
            for (name, _), t in zip(GROUP_SPECS, trial_tensors):
                if t.numel() == 0:
                    continue
                print(f"  DIAG trial_tensors[alpha={alpha}][{name}]: "
                      f"isnan={torch.isnan(t).any().item()} isinf={torch.isinf(t).any().item()} "
                      f"min={t.min().item():.4g} max={t.max().item():.4g}")
                if name == "xyz":
                    print(f"    z-range: min={t[:, 2].min().item():.4g} max={t[:, 2].max().item():.4g}")
        trial_render = _render_only(gaussians, trial_tensors, viewpoint_cam, pipe, background)
        torch.cuda.synchronize()
        if verbose:
            print(f"  DIAG trial_render[alpha={alpha}]: isnan={torch.isnan(trial_render).any().item()} "
                  f"isinf={torch.isinf(trial_render).any().item()}")
        with torch.no_grad():
            trial_loss = ((trial_render - gt_image) * mask_c).abs().mean().item()
        if verbose:
            print(f"  DIAG line-search[alpha={alpha}]: base_loss={base_loss:.6f} trial_loss={trial_loss:.6f}")
        if trial_loss < base_loss:
            accepted_alpha = alpha
            accepted_tensors = trial_tensors
            break

    if accepted_alpha > 0.0:
        for (name, attr), new_t in zip(GROUP_SPECS, accepted_tensors):
            optimizable = gaussians.replace_tensor_to_optimizer(new_t, name)
            setattr(gaussians, attr, optimizable[name])
            torch.cuda.synchronize()
            if verbose:
                live = getattr(gaussians, attr)
                print(f"  DIAG post-apply[{name}]: isnan={torch.isnan(live).any().item()} "
                      f"isinf={torch.isinf(live).any().item()}")

    # diag_trace[:gn_diag_probes] are the Hutchinson preconditioner probes, the rest are the
    # actual PCG iterations' Av calls -- kept separate so a blowup can be localized to one or
    # the other.
    n_probes = opt.gn_diag_probes
    probe_trace = diag_trace[:n_probes]
    cg_trace = diag_trace[n_probes:]
    return {
        "cg_iters": len(history),
        "rel_res_final": history[-1] if history else None,
        "rel_res_best": rel_res_best,
        "rel_res_history": history,
        "accepted_alpha": accepted_alpha,
        "base_loss": base_loss,
        "n_gaussians": graph["n"],
        "wall_time": _time.time() - t0,
        "probe_h": [d["h"] for d in probe_trace],
        "probe_JTJv_norm": [d["JTJv_norm"] for d in probe_trace],
        "cg_h": [d["h"] for d in cg_trace],
        "cg_v_norm": [d["v_norm"] for d in cg_trace],
        "cg_v_tilde_norm": [d.get("v_tilde_norm") for d in cg_trace],
        "cg_Jv_img_norm": [d["Jv_img_norm"] for d in cg_trace],
        "cg_JTJv_norm": [d["JTJv_norm"] for d in cg_trace],
        "group_scales": dict(zip([name for name, _ in GROUP_SPECS], group_scales)),
    }
