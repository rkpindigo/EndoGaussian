/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#ifndef CUDA_RASTERIZER_FORWARD_H_INCLUDED
#define CUDA_RASTERIZER_FORWARD_H_INCLUDED

#include <cuda.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

namespace FORWARD
{
	// Perform initial steps for each Gaussian prior to rasterization.
	void preprocess(int P, int D, int M,
		const float* orig_points,
		const glm::vec3* scales,
		const float scale_modifier,
		const glm::vec4* rotations,
		const float* opacities,
		const float* shs,
		bool* clamped,
		const float* cov3D_precomp,
		const float* colors_precomp,
		const float* viewmatrix,
		const float* projmatrix,
		const glm::vec3* cam_pos,
		const int W, int H,
		const float focal_x, float focal_y,
		const float tan_fovx, float tan_fovy,
		int* radii,
		float2* points_xy_image,
		float* depths,
		float* cov3Ds,
		float* colors,
		float4* conic_opacity,
		const dim3 grid,
		uint32_t* tiles_touched,
		bool prefiltered);

	// Main rasterization method.
	void render(
		const dim3 grid, dim3 block,
		const uint2* ranges,
		const uint32_t* point_list,
		int W, int H,
		const float2* points_xy_image,
		const float* features,
		const float* depths,
		const float4* conic_opacity,
		float* final_T,
		uint32_t* n_contrib,
		const float* bg_color,
		float* out_color,
		float* out_depth);

	// Forward-mode AD (Jacobian-vector product) companion to preprocess(). Reuses the PRIMAL
	// per-Gaussian buffers preprocess() already wrote (cov3Ds, conic_opacity, colors, depths,
	// means2D, radii, clamped -- all read-only here); takes a tangent direction on the inputs
	// and produces tangent buffers for means2D/conic_opacity(+opacity)/colors/depths. See
	// assets/compressionAlgStatement.pdf and /home/rpatro/.claude/plans/scalable-crafting-wreath.md.
	void preprocessJVP(int P, int D, int M,
		const float* orig_points,
		const float* d_means3D,
		const glm::vec3* scales,
		const glm::vec3* d_scales,
		const float scale_modifier,
		const glm::vec4* rotations,
		const glm::vec4* d_rotations,
		const float* opacities,
		const float* d_opacities,
		const float* shs,
		const float* d_shs,
		const bool* clamped,
		const float* cov3D_precomp,
		const float* d_cov3D_precomp,
		const float* viewmatrix,
		const float* projmatrix,
		const glm::vec3* cam_pos,
		const int W, int H,
		const float focal_x, float focal_y,
		const float tan_fovx, float tan_fovy,
		const int* radii,
		const float* cov3Ds,
		const float* colors,
		float2* d_means2D,
		float* d_depths,
		float* d_cov3Ds,
		float* d_colors,
		float4* d_conic_opacity);

	// Forward-mode AD companion to render(): same tile/block structure and traversal ORDER as
	// render() (front-to-back -- a genuine forward sweep, no reverse "T-undividing"), carrying
	// (T, d_T)/(C, d_C) pairs through the compositing recurrence. Control flow (early-exit
	// decisions) is governed by the PRIMAL values only, exactly as in render().
	void renderJVP(
		const dim3 grid, dim3 block,
		const uint2* ranges,
		const uint32_t* point_list,
		int W, int H,
		const float2* points_xy_image,
		const float2* d_means2D,
		const float* features,
		const float* d_colors,
		const float* depths,
		const float* d_depths,
		const float4* conic_opacity,
		const float4* d_conic_opacity,
		const float* bg_color,
		float* d_out_color,
		float* d_out_depth);
}


#endif
