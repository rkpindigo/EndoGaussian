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

from argparse import ArgumentParser, Namespace
import sys
import os

class GroupParams:
    pass

class ParamGroup:
    def __init__(self, parser: ArgumentParser, name : str, fill_none = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None 
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group

class ModelParams(ParamGroup): 
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 3
        self._source_path = ""
        self._model_path = ""
        self._images = "images"
        self._resolution = -1
        self._white_background = False
        self.data_device = "cuda"
        self.eval = True
        self.render_process=False
        self.extra_mark = None
        self.camera_extent = None
        self.mode = 'binocular'
        self.no_fine = False
        self.init_pts = 200_000
        self.endo_downsample = 1.0
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g

class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.debug = False
        super().__init__(parser, "Pipeline Parameters")

class ModelHiddenParams(ParamGroup):
    def __init__(self, parser):
        self.net_width = 64
        self.timebase_pe = 4
        self.defor_depth = 1
        self.posebase_pe = 10
        self.scale_rotation_pe = 2
        self.opacity_pe = 2
        self.timenet_width = 64
        self.timenet_output = 32
        self.bounds = 1.6
        self.plane_tv_weight = 0.0001
        self.time_smoothness_weight = 0.01
        self.l1_time_planes = 0.0001
        self.kplanes_config = {
                             'grid_dimensions': 2,
                             'input_coordinate_dim': 4,
                             'output_coordinate_dim': 32,
                             'resolution': [64, 64, 64, 25]
                            }
        self.multires = [1, 2, 4, 8]
        self.no_dx=False
        self.no_grid=False
        self.no_dx=False
        self.no_ds=False
        self.no_dr=False
        self.no_do=False
        super().__init__(parser, "ModelHiddenParams")
        
class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.dataloader=False
        self.iterations = 30_000
        self.coarse_iterations = 3000
        self.coarse_reference_frame = 0
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 20_000
        self.deformation_lr_init = 0.00016
        self.deformation_lr_final = 0.000016
        self.deformation_lr_delay_mult = 0.01
        self.grid_lr_init = 0.0016
        self.grid_lr_final = 0.00016

        self.feature_lr = 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.percent_dense = 0.01
        self.lambda_dssim = 0
        self.lambda_lpips = 0
        self.lambda_anisotropic = 0
        self.anisotropic_ratio_threshold = 3.0

        # Depth-discontinuity-aware TV loss -- see utils/loss_utils.py's
        # compute_depth_edge_mask and its use in train.py. The scene-wide image/depth TV terms
        # (img_tvloss/depth_tvloss below) otherwise penalize ANY sharp gradient in the rendered
        # depth map, including genuine occlusion boundaries (one surface in front of another,
        # disconnected in 3D) -- with every camera pose in a scene like this literally static,
        # there is no second viewpoint anywhere in the sequence to push back against TV smoothing
        # a real 3D step into a false soft ramp, which bakes in a permanent stretched/"flying"
        # bridge of Gaussians connecting the two surfaces. A single frame's raw depth gradient
        # can't tell a real edge apart from one frame's stereo-matching noise (e.g. a specular
        # highlight producing a sharp but WRONG jump on what's actually one continuous surface)
        # -- which TV smoothing over is the only thing currently correcting, since there's no
        # parallax here to cross-check depth either. So an edge only counts as "real" (and gets
        # excluded from the TV penalty) if it shows up at the same screen-space location across
        # at least tv_edge_consistency_threshold of all training frames. Disabled by default --
        # only meaningful on scenes with a genuine static-pose depth discontinuity.
        self.tv_edge_aware = False
        self.tv_edge_grad_threshold = 0.02  # relative to each frame's own (depth / depth.max())
        self.tv_edge_consistency_threshold = 0.6

        self.weight_constraint_init= 1
        self.weight_constraint_after = 0.2
        self.weight_decay_iteration = 5000
        self.opacity_reset_interval = 3000
        self.densification_interval = 100
        self.densify_from_iter = 500
        self.densify_until_iter = 15_000
        self.densify_grad_threshold_coarse = 0.0002
        self.densify_grad_threshold_fine_init = 0.0002
        self.densify_grad_threshold_after = 0.0002
        self.max_gaussians = 2_000_000  # matches train.py's prior hardcoded densify() cap --
                                         # exposed here so a scene prone to runaway densification
                                         # (e.g. after raising position/deformation LR) can set a
                                         # tighter, GPU-memory-safe cap without affecting others.
        self.pruning_from_iter = 500
        self.pruning_interval = 100
        self.opacity_threshold_coarse = 0.005
        self.opacity_threshold_fine_init = 0.005
        self.opacity_threshold_fine_after = 0.005

        # Matrix-free preconditioned Gauss-Newton/PCG optimizer (coarse stage only) --
        # see scene/gauss_newton_pcg.py and assets/compressionAlgStatement.pdf. Disabled by
        # default; every gn_interval-th coarse iteration runs one GN+PCG step instead of the
        # normal Adam step when enabled.
        self.use_gn_pcg = False
        self.gn_interval = 100
        self.gn_lambda = 1.0
        # Classic Levenberg-Marquardt step damping (J^T J + gn_lambda_ridge*I) delta = J^T r,
        # applied in the preconditioner's nondimensionalized ("tilde") space uniformly across
        # ALL 6 parameter groups -- NOT the same thing as gn_lambda*K above, which is a spatial
        # smoothness PRIOR that only ever touches the xyz block (K_apply_flat zeroes every other
        # group). scaling/rotation/opacity/color have no damping at all without this: confirmed
        # via real diagnostics that an exact (gn_fd_mode="jvp") solve on a single-view fit
        # produces near-singular J^T J directions there and, with zero damping, an exact but
        # enormous (hundreds-of-units, raw-space) step that saturates every clamp in
        # _CLAMP_BOUNDS simultaneously and degenerately overloads the rasterizer's tile binning.
        self.gn_lambda_ridge = 1.0
        self.gn_k_neighbors = 8
        self.gn_sigma = None  # None -> use median neighbor distance per stiffness graph build
        self.gn_max_cg_iter = 30
        self.gn_cg_tol = 1e-3
        self.gn_fd_mode = "central"  # "central" (2 renders/CG-iter, O(h^2)) or "forward" (1 render, O(h))
        self.gn_diag_probes = 4  # Hutchinson probes for the Jacobi preconditioner's diag(J^T J) estimate

        super().__init__(parser, "Optimization Parameters")

def get_combined_args(parser : ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
        pass
    args_cfgfile = eval(cfgfile_string)

    merged_dict = vars(args_cfgfile).copy()
    for k,v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    return Namespace(**merged_dict)
