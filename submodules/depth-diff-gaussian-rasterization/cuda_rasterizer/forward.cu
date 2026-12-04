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

#include "forward.h"
#include "auxiliary.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

// Forward method for converting the input spherical harmonics
// coefficients of each Gaussian to a simple RGB color.
__device__ glm::vec3 computeColorFromSH(int idx, int deg, int max_coeffs, const glm::vec3* means, glm::vec3 campos, const float* shs, bool* clamped)
{
	// The implementation is loosely based on code for 
	// "Differentiable Point-Based Radiance Fields for 
	// Efficient View Synthesis" by Zhang et al. (2022)
	glm::vec3 pos = means[idx];
	glm::vec3 dir = pos - campos;
	dir = dir / glm::length(dir);

	glm::vec3* sh = ((glm::vec3*)shs) + idx * max_coeffs;
	glm::vec3 result = SH_C0 * sh[0];

	if (deg > 0)
	{
		float x = dir.x;
		float y = dir.y;
		float z = dir.z;
		result = result - SH_C1 * y * sh[1] + SH_C1 * z * sh[2] - SH_C1 * x * sh[3];

		if (deg > 1)
		{
			float xx = x * x, yy = y * y, zz = z * z;
			float xy = x * y, yz = y * z, xz = x * z;
			result = result +
				SH_C2[0] * xy * sh[4] +
				SH_C2[1] * yz * sh[5] +
				SH_C2[2] * (2.0f * zz - xx - yy) * sh[6] +
				SH_C2[3] * xz * sh[7] +
				SH_C2[4] * (xx - yy) * sh[8];

			if (deg > 2)
			{
				result = result +
					SH_C3[0] * y * (3.0f * xx - yy) * sh[9] +
					SH_C3[1] * xy * z * sh[10] +
					SH_C3[2] * y * (4.0f * zz - xx - yy) * sh[11] +
					SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * sh[12] +
					SH_C3[4] * x * (4.0f * zz - xx - yy) * sh[13] +
					SH_C3[5] * z * (xx - yy) * sh[14] +
					SH_C3[6] * x * (xx - 3.0f * yy) * sh[15];
			}
		}
	}
	result += 0.5f;

	// RGB colors are clamped to positive values. If values are
	// clamped, we need to keep track of this for the backward pass.
	clamped[3 * idx + 0] = (result.x < 0);
	clamped[3 * idx + 1] = (result.y < 0);
	clamped[3 * idx + 2] = (result.z < 0);
	return glm::max(result, 0.0f);
}

// Forward version of 2D covariance matrix computation
__device__ float3 computeCov2D(const float3& mean, float focal_x, float focal_y, float tan_fovx, float tan_fovy, const float* cov3D, const float* viewmatrix)
{
	// The following models the steps outlined by equations 29
	// and 31 in "EWA Splatting" (Zwicker et al., 2002). 
	// Additionally considers aspect / scaling of viewport.
	// Transposes used to account for row-/column-major conventions.
	float3 t = transformPoint4x3(mean, viewmatrix);

	const float limx = 1.3f * tan_fovx;
	const float limy = 1.3f * tan_fovy;
	const float txtz = t.x / t.z;
	const float tytz = t.y / t.z;
	t.x = min(limx, max(-limx, txtz)) * t.z;
	t.y = min(limy, max(-limy, tytz)) * t.z;

	glm::mat3 J = glm::mat3(
		focal_x / t.z, 0.0f, -(focal_x * t.x) / (t.z * t.z),
		0.0f, focal_y / t.z, -(focal_y * t.y) / (t.z * t.z),
		0, 0, 0);

	glm::mat3 W = glm::mat3(
		viewmatrix[0], viewmatrix[4], viewmatrix[8],
		viewmatrix[1], viewmatrix[5], viewmatrix[9],
		viewmatrix[2], viewmatrix[6], viewmatrix[10]);

	glm::mat3 T = W * J;

	glm::mat3 Vrk = glm::mat3(
		cov3D[0], cov3D[1], cov3D[2],
		cov3D[1], cov3D[3], cov3D[4],
		cov3D[2], cov3D[4], cov3D[5]);

	glm::mat3 cov = glm::transpose(T) * glm::transpose(Vrk) * T;

	// Apply low-pass filter: every Gaussian should be at least
	// one pixel wide/high. Discard 3rd row and column.
	cov[0][0] += 0.3f;
	cov[1][1] += 0.3f;
	return { float(cov[0][0]), float(cov[0][1]), float(cov[1][1]) };
}

// Forward method for converting scale and rotation properties of each
// Gaussian to a 3D covariance matrix in world space. Also takes care
// of quaternion normalization.
__device__ void computeCov3D(const glm::vec3 scale, float mod, const glm::vec4 rot, float* cov3D)
{
	// Create scaling matrix
	glm::mat3 S = glm::mat3(1.0f);
	S[0][0] = mod * scale.x;
	S[1][1] = mod * scale.y;
	S[2][2] = mod * scale.z;

	// Normalize quaternion to get valid rotation
	glm::vec4 q = rot;// / glm::length(rot);
	float r = q.x;
	float x = q.y;
	float y = q.z;
	float z = q.w;

	// Compute rotation matrix from quaternion
	glm::mat3 R = glm::mat3(
		1.f - 2.f * (y * y + z * z), 2.f * (x * y - r * z), 2.f * (x * z + r * y),
		2.f * (x * y + r * z), 1.f - 2.f * (x * x + z * z), 2.f * (y * z - r * x),
		2.f * (x * z - r * y), 2.f * (y * z + r * x), 1.f - 2.f * (x * x + y * y)
	);

	glm::mat3 M = S * R;

	// Compute 3D world covariance matrix Sigma
	glm::mat3 Sigma = glm::transpose(M) * M;

	// Covariance is symmetric, only store upper right
	cov3D[0] = Sigma[0][0];
	cov3D[1] = Sigma[0][1];
	cov3D[2] = Sigma[0][2];
	cov3D[3] = Sigma[1][1];
	cov3D[4] = Sigma[1][2];
	cov3D[5] = Sigma[2][2];
}

// Perform initial steps for each Gaussian prior to rasterization.
template<int C>
__global__ void preprocessCUDA(int P, int D, int M,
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
	const float tan_fovx, float tan_fovy,
	const float focal_x, float focal_y,
	int* radii,
	float2* points_xy_image,
	float* depths,
	float* cov3Ds,
	float* rgb,
	float4* conic_opacity,
	const dim3 grid,
	uint32_t* tiles_touched,
	bool prefiltered)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	// Initialize radius and touched tiles to 0. If this isn't changed,
	// this Gaussian will not be processed further.
	radii[idx] = 0;
	tiles_touched[idx] = 0;

	// Perform near culling, quit if outside.
	float3 p_view;
	if (!in_frustum(idx, orig_points, viewmatrix, projmatrix, prefiltered, p_view))
		return;

	// Transform point by projecting
	float3 p_orig = { orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2] };
	float4 p_hom = transformPoint4x4(p_orig, projmatrix);
	float p_w = 1.0f / (p_hom.w + 0.0000001f);
	float3 p_proj = { p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w };

	// If 3D covariance matrix is precomputed, use it, otherwise compute
	// from scaling and rotation parameters. 
	const float* cov3D;
	if (cov3D_precomp != nullptr)
	{
		cov3D = cov3D_precomp + idx * 6;
	}
	else
	{
		computeCov3D(scales[idx], scale_modifier, rotations[idx], cov3Ds + idx * 6);
		cov3D = cov3Ds + idx * 6;
	}

	// Compute 2D screen-space covariance matrix
	float3 cov = computeCov2D(p_orig, focal_x, focal_y, tan_fovx, tan_fovy, cov3D, viewmatrix);

	// Invert covariance (EWA algorithm)
	float det = (cov.x * cov.z - cov.y * cov.y);
	if (det == 0.0f)
		return;
	float det_inv = 1.f / det;
	float3 conic = { cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv };

	// Compute extent in screen space (by finding eigenvalues of
	// 2D covariance matrix). Use extent to compute a bounding rectangle
	// of screen-space tiles that this Gaussian overlaps with. Quit if
	// rectangle covers 0 tiles. 
	float mid = 0.5f * (cov.x + cov.z);
	float lambda1 = mid + sqrt(max(0.1f, mid * mid - det));
	float lambda2 = mid - sqrt(max(0.1f, mid * mid - det));
	float my_radius = ceil(3.f * sqrt(max(lambda1, lambda2)));
	float2 point_image = { ndc2Pix(p_proj.x, W), ndc2Pix(p_proj.y, H) };
	uint2 rect_min, rect_max;
	getRect(point_image, my_radius, rect_min, rect_max, grid);
	if ((rect_max.x - rect_min.x) * (rect_max.y - rect_min.y) == 0)
		return;

	// If colors have been precomputed, use them, otherwise convert
	// spherical harmonics coefficients to RGB color.
	if (colors_precomp == nullptr)
	{
		glm::vec3 result = computeColorFromSH(idx, D, M, (glm::vec3*)orig_points, *cam_pos, shs, clamped);
		rgb[idx * C + 0] = result.x;
		rgb[idx * C + 1] = result.y;
		rgb[idx * C + 2] = result.z;
	}

	// Store some useful helper data for the next steps.
	depths[idx] = p_view.z;
	radii[idx] = my_radius;
	points_xy_image[idx] = point_image;
	// Inverse 2D covariance and opacity neatly pack into one float4
	conic_opacity[idx] = { conic.x, conic.y, conic.z, opacities[idx] };
	tiles_touched[idx] = (rect_max.y - rect_min.y) * (rect_max.x - rect_min.x);
}

// Main rasterization method. Collaboratively works on one tile per
// block, each thread treats one pixel. Alternates between fetching 
// and rasterizing data.
template <uint32_t CHANNELS>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	const float2* __restrict__ points_xy_image,
	const float* __restrict__ features,
	const float* __restrict__ depths,
	const float4* __restrict__ conic_opacity,
	float* __restrict__ final_T,
	uint32_t* __restrict__ n_contrib,
	const float* __restrict__ bg_color,
	float* __restrict__ out_color,
	float* __restrict__ out_depth)
{
	// Identify current tile and associated min/max pixel range.
	auto block = cg::this_thread_block();
	uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y , H) };
	uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	uint32_t pix_id = W * pix.y + pix.x;
	float2 pixf = { (float)pix.x, (float)pix.y };

	// Check if this thread is associated with a valid pixel or outside.
	bool inside = pix.x < W&& pix.y < H;
	// Done threads can help with fetching, but don't rasterize
	bool done = !inside;

	// Load start/end range of IDs to process in bit sorted list.
	uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
	int toDo = range.y - range.x;

	// Allocate storage for batches of collectively fetched data.
	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float4 collected_conic_opacity[BLOCK_SIZE];

	// Initialize helper variables
	float T = 1.0f;
	uint32_t contributor = 0;
	uint32_t last_contributor = 0;
	float C[CHANNELS] = { 0 };
	float D = { 0 };

	// Iterate over batches until all done or range is complete
	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		// End if entire block votes that it is done rasterizing
		int num_done = __syncthreads_count(done);
		if (num_done == BLOCK_SIZE)
			break;

		// Collectively fetch per-Gaussian data from global to shared
		int progress = i * BLOCK_SIZE + block.thread_rank();
		if (range.x + progress < range.y)
		{
			int coll_id = point_list[range.x + progress];
			collected_id[block.thread_rank()] = coll_id;
			collected_xy[block.thread_rank()] = points_xy_image[coll_id];
			collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
		}
		block.sync();

		// Iterate over current batch
		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		{
			// Keep track of current position in range
			contributor++;

			// Resample using conic matrix (cf. "Surface 
			// Splatting" by Zwicker et al., 2001)
			float2 xy = collected_xy[j];
			float2 d = { xy.x - pixf.x, xy.y - pixf.y };
			float4 con_o = collected_conic_opacity[j];
			float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
			if (power > 0.0f)
				continue;

			// Eq. (2) from 3D Gaussian splatting paper.
			// Obtain alpha by multiplying with Gaussian opacity
			// and its exponential falloff from mean.
			// Avoid numerical instabilities (see paper appendix). 
			float alpha = min(0.99f, con_o.w * exp(power));
			if (alpha < 1.0f / 255.0f)
				continue;
			float test_T = T * (1 - alpha);
			if (test_T < 0.0001f)
			{
				done = true;
				continue;
			}

			// Eq. (3) from 3D Gaussian splatting paper.
			for (int ch = 0; ch < CHANNELS; ch++)
				C[ch] += features[collected_id[j] * CHANNELS + ch] * alpha * T;
			D += depths[collected_id[j]] * alpha * T;

			T = test_T;

			// Keep track of last range entry to update this
			// pixel.
			last_contributor = contributor;
		}
	}

	// All threads that treat valid pixel write out their final
	// rendering data to the frame and auxiliary buffers.
	if (inside)
	{
		final_T[pix_id] = T;
		n_contrib[pix_id] = last_contributor;
		for (int ch = 0; ch < CHANNELS; ch++)
			out_color[ch * H * W + pix_id] = C[ch] + T * bg_color[ch];
		out_depth[pix_id] = D;
	}
}

void FORWARD::render(
	const dim3 grid, dim3 block,
	const uint2* ranges,
	const uint32_t* point_list,
	int W, int H,
	const float2* means2D,
	const float* colors,
	const float* depths,
	const float4* conic_opacity,
	float* final_T,
	uint32_t* n_contrib,
	const float* bg_color,
	float* out_color,
	float* out_depth)
{
	renderCUDA<NUM_CHANNELS> << <grid, block >> > (
		ranges,
		point_list,
		W, H,
		means2D,
		colors,
		depths,
		conic_opacity,
		final_T,
		n_contrib,
		bg_color,
		out_color,
		out_depth);
}

void FORWARD::preprocess(int P, int D, int M,
	const float* means3D,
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
	float2* means2D,
	float* depths,
	float* cov3Ds,
	float* rgb,
	float4* conic_opacity,
	const dim3 grid,
	uint32_t* tiles_touched,
	bool prefiltered)
{
	preprocessCUDA<NUM_CHANNELS> << <(P + 255) / 256, 256 >> > (
		P, D, M,
		means3D,
		scales,
		scale_modifier,
		rotations,
		opacities,
		shs,
		clamped,
		cov3D_precomp,
		colors_precomp,
		viewmatrix,
		projmatrix,
		cam_pos,
		W, H,
		tan_fovx, tan_fovy,
		focal_x, focal_y,
		radii,
		means2D,
		depths,
		cov3Ds,
		rgb,
		conic_opacity,
		grid,
		tiles_touched,
		prefiltered
		);
}

// ============================================================================================
// Forward-mode AD (Jacobian-vector product) companions to the above, for the GN+PCG optimizer's
// exact Jv (see assets/compressionAlgStatement.pdf and
// /home/rpatro/.claude/plans/scalable-crafting-wreath.md). Each JVP function mirrors its primal
// counterpart's structure exactly and, where possible, is derived by reading off the matching
// partial derivative backward.cu already computes (as an adjoint) and applying it in the
// forward direction instead -- lower risk than re-deriving fresh calculus.

// Forward-mode companion to computeCov3D: product-rule differentiation of
// cov3D = transpose(S*R) * (S*R), through dS (scale) and dR (rotation matrix from quaternion).
__device__ void computeCov3DJVP(const glm::vec3 scale, const glm::vec3 d_scale, float mod, const glm::vec4 rot, const glm::vec4 d_rot, float* d_cov3D)
{
	glm::mat3 S = glm::mat3(1.0f);
	S[0][0] = mod * scale.x;
	S[1][1] = mod * scale.y;
	S[2][2] = mod * scale.z;

	glm::mat3 dS = glm::mat3(0.0f);
	dS[0][0] = mod * d_scale.x;
	dS[1][1] = mod * d_scale.y;
	dS[2][2] = mod * d_scale.z;

	glm::vec4 q = rot;
	float r = q.x, x = q.y, y = q.z, z = q.w;
	glm::vec4 dq = d_rot;
	float dr = dq.x, dx = dq.y, dy = dq.z, dz = dq.w;

	glm::mat3 R = glm::mat3(
		1.f - 2.f * (y * y + z * z), 2.f * (x * y - r * z), 2.f * (x * z + r * y),
		2.f * (x * y + r * z), 1.f - 2.f * (x * x + z * z), 2.f * (y * z - r * x),
		2.f * (x * z - r * y), 2.f * (y * z + r * x), 1.f - 2.f * (x * x + y * y)
	);

	// Elementwise derivative of each of R's 9 entries above, w.r.t. (dr,dx,dy,dz) -- same
	// argument positions, no reinterpretation of glm's column-major layout needed.
	glm::mat3 dR = glm::mat3(
		-4.f * (y * dy + z * dz),              2.f * (dx * y + x * dy - dr * z - r * dz), 2.f * (dx * z + x * dz + dr * y + r * dy),
		2.f * (dx * y + x * dy + dr * z + r * dz), -4.f * (x * dx + z * dz),               2.f * (dy * z + y * dz - dr * x - r * dx),
		2.f * (dx * z + x * dz - dr * y - r * dy), 2.f * (dy * z + y * dz + dr * x + r * dx), -4.f * (x * dx + y * dy)
	);

	glm::mat3 M = S * R;
	glm::mat3 dM = dS * R + S * dR;

	// Sigma = transpose(M) * M, product rule.
	glm::mat3 dSigma = glm::transpose(dM) * M + glm::transpose(M) * dM;

	d_cov3D[0] = dSigma[0][0];
	d_cov3D[1] = dSigma[0][1];
	d_cov3D[2] = dSigma[0][2];
	d_cov3D[3] = dSigma[1][1];
	d_cov3D[4] = dSigma[1][2];
	d_cov3D[5] = dSigma[2][2];
}

// Forward-mode companion to computeCov2D (EWA projection). Returns the tangent of the 2D
// COVARIANCE (cov.x/y/z), matching computeCov2D's own return convention -- the conic (inverse)
// tangent is computed separately by the caller, mirroring preprocessCUDA's own structure.
__device__ float3 computeCov2DJVP(const float3& mean, const float3& d_mean, float focal_x, float focal_y, float tan_fovx, float tan_fovy, const float* cov3D, const float* d_cov3D, const float* viewmatrix)
{
	float3 t = transformPoint4x3(mean, viewmatrix);
	// transformVec4x3 (not transformPoint4x3): a tangent direction has no translation component.
	float3 dt_raw = transformVec4x3(d_mean, viewmatrix);

	const float limx = 1.3f * tan_fovx;
	const float limy = 1.3f * tan_fovy;
	const float txtz = t.x / t.z;
	const float tytz = t.y / t.z;
	// Same 0/1 gating backward.cu's computeCov2DCUDA already uses for this clamp -- mirrored
	// exactly (including its simplification of ignoring the clamp's own t.z cross-term) for
	// consistency with the already-trusted adjoint code.
	const float x_grad_mul = (txtz < -limx || txtz > limx) ? 0.f : 1.f;
	const float y_grad_mul = (tytz < -limy || tytz > limy) ? 0.f : 1.f;
	t.x = min(limx, max(-limx, txtz)) * t.z;
	t.y = min(limy, max(-limy, tytz)) * t.z;

	float3 dt;
	dt.x = x_grad_mul * dt_raw.x;
	dt.y = y_grad_mul * dt_raw.y;
	dt.z = dt_raw.z;

	glm::mat3 J = glm::mat3(
		focal_x / t.z, 0.0f, -(focal_x * t.x) / (t.z * t.z),
		0.0f, focal_y / t.z, -(focal_y * t.y) / (t.z * t.z),
		0, 0, 0);

	float tz2 = t.z * t.z;
	float tz3 = tz2 * t.z;
	glm::mat3 dJ = glm::mat3(
		-focal_x / tz2 * dt.z, 0.0f, (-focal_x * dt.x) / tz2 + (2.f * focal_x * t.x * dt.z) / tz3,
		0.0f, -focal_y / tz2 * dt.z, (-focal_y * dt.y) / tz2 + (2.f * focal_y * t.y * dt.z) / tz3,
		0, 0, 0);

	glm::mat3 W = glm::mat3(
		viewmatrix[0], viewmatrix[4], viewmatrix[8],
		viewmatrix[1], viewmatrix[5], viewmatrix[9],
		viewmatrix[2], viewmatrix[6], viewmatrix[10]);

	glm::mat3 T = W * J;
	glm::mat3 dT = W * dJ;  // W (camera rotation) is constant w.r.t. Gaussian params.

	glm::mat3 Vrk = glm::mat3(
		cov3D[0], cov3D[1], cov3D[2],
		cov3D[1], cov3D[3], cov3D[4],
		cov3D[2], cov3D[4], cov3D[5]);
	glm::mat3 dVrk = glm::mat3(
		d_cov3D[0], d_cov3D[1], d_cov3D[2],
		d_cov3D[1], d_cov3D[3], d_cov3D[4],
		d_cov3D[2], d_cov3D[4], d_cov3D[5]);

	// cov2D = transpose(T) * transpose(Vrk) * T -- product rule across all three factors.
	glm::mat3 dcov = glm::transpose(dT) * glm::transpose(Vrk) * T
	               + glm::transpose(T) * glm::transpose(dVrk) * T
	               + glm::transpose(T) * glm::transpose(Vrk) * dT;

	// cov[0][0] += 0.3f; cov[1][1] += 0.3f -- constant shift, derivative unaffected.
	return { float(dcov[0][0]), float(dcov[0][1]), float(dcov[1][1]) };
}

// Forward-mode companion to computeColorFromSH. Splits into the two terms the product rule
// gives for `result = sum_k c_k(dir) * sh[k]`: the chain-rule term through dir (reusing
// backward.cu's own dRGBdx/dRGBdy/dRGBdz accumulators, which ARE d(result)/d(dir) by
// construction) dotted with the tangent of dir, plus the direct term (forward's own color
// formula, with sh[k] -> d_sh[k], dir held at its primal value).
__device__ glm::vec3 computeColorFromSHJVP(int idx, int deg, int max_coeffs, const glm::vec3* means, const glm::vec3* d_means, glm::vec3 campos, const float* shs, const float* d_shs, const bool* clamped)
{
	glm::vec3 pos = means[idx];
	glm::vec3 d_pos = d_means[idx];
	glm::vec3 dir_orig = pos - campos;
	glm::vec3 dir = dir_orig / glm::length(dir_orig);

	// The Jacobian of normalize(v) is symmetric, so dnormvdv (originally written to adjoint a
	// gradient back through normalize) is literally the same formula as its JVP -- reused as-is.
	float3 d_dir_f3 = dnormvdv(float3{ dir_orig.x, dir_orig.y, dir_orig.z }, float3{ d_pos.x, d_pos.y, d_pos.z });
	glm::vec3 d_dir = glm::vec3(d_dir_f3.x, d_dir_f3.y, d_dir_f3.z);

	glm::vec3* sh = ((glm::vec3*)shs) + idx * max_coeffs;
	glm::vec3* d_sh = ((glm::vec3*)d_shs) + idx * max_coeffs;

	glm::vec3 d_result = SH_C0 * d_sh[0];

	glm::vec3 dRGBdx(0, 0, 0);
	glm::vec3 dRGBdy(0, 0, 0);
	glm::vec3 dRGBdz(0, 0, 0);
	float x = dir.x;
	float y = dir.y;
	float z = dir.z;

	if (deg > 0)
	{
		d_result += -SH_C1 * y * d_sh[1] + SH_C1 * z * d_sh[2] - SH_C1 * x * d_sh[3];

		dRGBdx = -SH_C1 * sh[3];
		dRGBdy = -SH_C1 * sh[1];
		dRGBdz = SH_C1 * sh[2];

		if (deg > 1)
		{
			float xx = x * x, yy = y * y, zz = z * z;
			float xy = x * y, yz = y * z, xz = x * z;

			d_result +=
				SH_C2[0] * xy * d_sh[4] +
				SH_C2[1] * yz * d_sh[5] +
				SH_C2[2] * (2.0f * zz - xx - yy) * d_sh[6] +
				SH_C2[3] * xz * d_sh[7] +
				SH_C2[4] * (xx - yy) * d_sh[8];

			dRGBdx += SH_C2[0] * y * sh[4] + SH_C2[2] * 2.f * -x * sh[6] + SH_C2[3] * z * sh[7] + SH_C2[4] * 2.f * x * sh[8];
			dRGBdy += SH_C2[0] * x * sh[4] + SH_C2[1] * z * sh[5] + SH_C2[2] * 2.f * -y * sh[6] + SH_C2[4] * 2.f * -y * sh[8];
			dRGBdz += SH_C2[1] * y * sh[5] + SH_C2[2] * 2.f * 2.f * z * sh[6] + SH_C2[3] * x * sh[7];

			if (deg > 2)
			{
				d_result +=
					SH_C3[0] * y * (3.0f * xx - yy) * d_sh[9] +
					SH_C3[1] * xy * z * d_sh[10] +
					SH_C3[2] * y * (4.0f * zz - xx - yy) * d_sh[11] +
					SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * d_sh[12] +
					SH_C3[4] * x * (4.0f * zz - xx - yy) * d_sh[13] +
					SH_C3[5] * z * (xx - yy) * d_sh[14] +
					SH_C3[6] * x * (xx - 3.0f * yy) * d_sh[15];

				dRGBdx += (
					SH_C3[0] * sh[9] * 3.f * 2.f * xy +
					SH_C3[1] * sh[10] * yz +
					SH_C3[2] * sh[11] * -2.f * xy +
					SH_C3[3] * sh[12] * -3.f * 2.f * xz +
					SH_C3[4] * sh[13] * (-3.f * xx + 4.f * zz - yy) +
					SH_C3[5] * sh[14] * 2.f * xz +
					SH_C3[6] * sh[15] * 3.f * (xx - yy));

				dRGBdy += (
					SH_C3[0] * sh[9] * 3.f * (xx - yy) +
					SH_C3[1] * sh[10] * xz +
					SH_C3[2] * sh[11] * (-3.f * yy + 4.f * zz - xx) +
					SH_C3[3] * sh[12] * -3.f * 2.f * yz +
					SH_C3[4] * sh[13] * -2.f * xy +
					SH_C3[5] * sh[14] * -2.f * yz +
					SH_C3[6] * sh[15] * -3.f * 2.f * xy);

				dRGBdz += (
					SH_C3[1] * sh[10] * xy +
					SH_C3[2] * sh[11] * 4.f * 2.f * yz +
					SH_C3[3] * sh[12] * 3.f * (2.f * zz - xx - yy) +
					SH_C3[4] * sh[13] * 4.f * 2.f * xz +
					SH_C3[5] * sh[14] * (xx - yy));
			}
		}
	}

	d_result += dRGBdx * d_dir.x + dRGBdy * d_dir.y + dRGBdz * d_dir.z;

	// result += 0.5f -- constant shift, derivative unaffected. Clamp mask reused as-is (same
	// PyTorch "zero gradient through a clamp" rule the primal pass already recorded).
	d_result.x *= clamped[3 * idx + 0] ? 0.f : 1.f;
	d_result.y *= clamped[3 * idx + 1] ? 0.f : 1.f;
	d_result.z *= clamped[3 * idx + 2] ? 0.f : 1.f;
	return d_result;
}

// Forward-mode companion to preprocessCUDA. Gated by radii (like BACKWARD's kernels) since
// culled Gaussians have zero primal AND tangent contribution; reads the PRIMAL cov3Ds/colors
// buffers the ordinary preprocess() call already wrote this outer GN step.
template<int C>
__global__ void preprocessJVPCUDA(int P, int D, int M,
	const float* orig_points,
	const float* d_orig_points,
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
	const float tan_fovx, float tan_fovy,
	const float focal_x, float focal_y,
	const int* radii,
	const float* cov3Ds,
	const float* colors,
	float2* d_points_xy_image,
	float* d_depths,
	float* d_cov3Ds,
	float* d_rgb,
	float4* d_conic_opacity)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P || !(radii[idx] > 0))
		return;

	float3 p_orig = { orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2] };
	float3 d_p_orig = { d_orig_points[3 * idx], d_orig_points[3 * idx + 1], d_orig_points[3 * idx + 2] };

	const float* cov3D;
	const float* d_cov3D;
	if (cov3D_precomp != nullptr)
	{
		cov3D = cov3D_precomp + idx * 6;
		d_cov3D = d_cov3D_precomp + idx * 6;
	}
	else
	{
		computeCov3DJVP(scales[idx], d_scales[idx], scale_modifier, rotations[idx], d_rotations[idx], d_cov3Ds + idx * 6);
		cov3D = cov3Ds + idx * 6;
		d_cov3D = d_cov3Ds + idx * 6;
	}

	float3 d_cov = computeCov2DJVP(p_orig, d_p_orig, focal_x, focal_y, tan_fovx, tan_fovy, cov3D, d_cov3D, viewmatrix);
	float3 cov = computeCov2D(p_orig, focal_x, focal_y, tan_fovx, tan_fovy, cov3D, viewmatrix);
	float det = (cov.x * cov.z - cov.y * cov.y);
	if (det == 0.0f)
		return;
	float det_inv = 1.f / det;
	float d_det = d_cov.x * cov.z + cov.x * d_cov.z - 2.f * cov.y * d_cov.y;
	float d_det_inv = -d_det * det_inv * det_inv;
	float d_conic_x = d_cov.z * det_inv + cov.z * d_det_inv;
	float d_conic_y = -(d_cov.y * det_inv + cov.y * d_det_inv);
	float d_conic_z = d_cov.x * det_inv + cov.x * d_det_inv;

	if (colors == nullptr)
	{
		glm::vec3 d_result = computeColorFromSHJVP(idx, D, M, (glm::vec3*)orig_points, (glm::vec3*)d_orig_points, *cam_pos, shs, d_shs, clamped);
		d_rgb[idx * C + 0] = d_result.x;
		d_rgb[idx * C + 1] = d_result.y;
		d_rgb[idx * C + 2] = d_result.z;
	}

	// Screen-space mean2D tangent: same mul1/mul2/p_w building blocks backward.cu's
	// preprocessCUDA already derives for the adjoint, recombined to contract over the INPUT
	// (mean) index instead of the output (grad_mean2D) index.
	float4 p_hom = transformPoint4x4(p_orig, projmatrix);
	float p_w = 1.0f / (p_hom.w + 0.0000001f);
	float mul1 = (projmatrix[0] * p_orig.x + projmatrix[4] * p_orig.y + projmatrix[8] * p_orig.z + projmatrix[12]) * p_w * p_w;
	float mul2 = (projmatrix[1] * p_orig.x + projmatrix[5] * p_orig.y + projmatrix[9] * p_orig.z + projmatrix[13]) * p_w * p_w;
	float d_p_proj_x = (projmatrix[0] * p_w - projmatrix[3] * mul1) * d_p_orig.x
	                  + (projmatrix[4] * p_w - projmatrix[7] * mul1) * d_p_orig.y
	                  + (projmatrix[8] * p_w - projmatrix[11] * mul1) * d_p_orig.z;
	float d_p_proj_y = (projmatrix[1] * p_w - projmatrix[3] * mul2) * d_p_orig.x
	                  + (projmatrix[5] * p_w - projmatrix[7] * mul2) * d_p_orig.y
	                  + (projmatrix[9] * p_w - projmatrix[11] * mul2) * d_p_orig.z;
	// ndc2Pix(v,S) = ((v+1)*S-1)*0.5 -- linear in v, so d(ndc2Pix) = dv * S * 0.5.
	d_points_xy_image[idx] = { d_p_proj_x * 0.5f * W, d_p_proj_y * 0.5f * H };

	float3 d_p_view = transformVec4x3(d_p_orig, viewmatrix);
	d_depths[idx] = d_p_view.z;

	d_conic_opacity[idx] = { d_conic_x, d_conic_y, d_conic_z, d_opacities[idx] };
}

// Forward-mode companion to renderCUDA. Same tile/block structure and the SAME traversal order
// (front-to-back, a genuine forward sweep -- no reverse "T-undividing" needed). Control flow
// (power/alpha/test_T early-exit decisions) is governed by PRIMAL values only, exactly as in
// renderCUDA; the tangent rides along wherever the primal goes.
template <uint32_t CHANNELS>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderJVPCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	const float2* __restrict__ points_xy_image,
	const float2* __restrict__ d_points_xy_image,
	const float* __restrict__ features,
	const float* __restrict__ d_features,
	const float* __restrict__ depths,
	const float* __restrict__ d_depths,
	const float4* __restrict__ conic_opacity,
	const float4* __restrict__ d_conic_opacity,
	const float* __restrict__ bg_color,
	float* __restrict__ d_out_color,
	float* __restrict__ d_out_depth)
{
	auto block = cg::this_thread_block();
	uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y, H) };
	uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	uint32_t pix_id = W * pix.y + pix.x;
	float2 pixf = { (float)pix.x, (float)pix.y };

	bool inside = pix.x < W && pix.y < H;
	bool done = !inside;

	uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
	int toDo = range.y - range.x;

	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float2 collected_d_xy[BLOCK_SIZE];
	__shared__ float4 collected_conic_opacity[BLOCK_SIZE];
	__shared__ float4 collected_d_conic_opacity[BLOCK_SIZE];

	float T = 1.0f;
	float d_T = 0.0f;
	float C[CHANNELS] = { 0 };
	float d_C[CHANNELS] = { 0 };
	float d_D = 0;

	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		int num_done = __syncthreads_count(done);
		if (num_done == BLOCK_SIZE)
			break;

		int progress = i * BLOCK_SIZE + block.thread_rank();
		if (range.x + progress < range.y)
		{
			int coll_id = point_list[range.x + progress];
			collected_id[block.thread_rank()] = coll_id;
			collected_xy[block.thread_rank()] = points_xy_image[coll_id];
			collected_d_xy[block.thread_rank()] = d_points_xy_image[coll_id];
			collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
			collected_d_conic_opacity[block.thread_rank()] = d_conic_opacity[coll_id];
		}
		block.sync();

		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		{
			float2 xy = collected_xy[j];
			float2 d_xy = collected_d_xy[j];
			float2 dd = { xy.x - pixf.x, xy.y - pixf.y };
			float2 d_dd = d_xy;  // the pixel coordinate itself has no tangent

			float4 con_o = collected_conic_opacity[j];
			float4 d_con_o = collected_d_conic_opacity[j];

			float power = -0.5f * (con_o.x * dd.x * dd.x + con_o.z * dd.y * dd.y) - con_o.y * dd.x * dd.y;
			if (power > 0.0f)
				continue;

			float G = exp(power);
			float alpha = min(0.99f, con_o.w * G);
			if (alpha < 1.0f / 255.0f)
				continue;
			float test_T = T * (1 - alpha);
			if (test_T < 0.0001f)
			{
				done = true;
				continue;
			}

			float d_power = -0.5f * (d_con_o.x * dd.x * dd.x + con_o.x * 2.f * dd.x * d_dd.x
				+ d_con_o.z * dd.y * dd.y + con_o.z * 2.f * dd.y * d_dd.y)
				- (d_con_o.y * dd.x * dd.y + con_o.y * d_dd.x * dd.y + con_o.y * dd.x * d_dd.y);
			// alpha = min(0.99, opacity*G); backward.cu itself never special-cases the 0.99
			// clamp in its own gradient either, so this is applied unconditionally here too,
			// for consistency with the already-trusted adjoint code.
			float d_alpha = G * (d_con_o.w + con_o.w * d_power);

			int cid = collected_id[j];
			for (int ch = 0; ch < CHANNELS; ch++)
			{
				float feat = features[cid * CHANNELS + ch];
				float d_feat = d_features[cid * CHANNELS + ch];
				d_C[ch] += d_feat * alpha * T + feat * (d_alpha * T + alpha * d_T);
				C[ch] += feat * alpha * T;
			}
			float depth_val = depths[cid];
			float d_depth_val = d_depths[cid];
			d_D += d_depth_val * alpha * T + depth_val * (d_alpha * T + alpha * d_T);

			d_T = d_T * (1.f - alpha) - T * d_alpha;
			T = test_T;
		}
	}

	if (inside)
	{
		for (int ch = 0; ch < CHANNELS; ch++)
			d_out_color[ch * H * W + pix_id] = d_C[ch] + d_T * bg_color[ch];
		d_out_depth[pix_id] = d_D;
	}
}

void FORWARD::preprocessJVP(int P, int D, int M,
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
	float4* d_conic_opacity)
{
	preprocessJVPCUDA<NUM_CHANNELS> << <(P + 255) / 256, 256 >> > (
		P, D, M,
		orig_points, d_means3D,
		scales, d_scales,
		scale_modifier,
		rotations, d_rotations,
		opacities, d_opacities,
		shs, d_shs,
		clamped,
		cov3D_precomp, d_cov3D_precomp,
		viewmatrix, projmatrix,
		cam_pos,
		W, H,
		tan_fovx, tan_fovy,
		focal_x, focal_y,
		radii,
		cov3Ds,
		colors,
		d_means2D,
		d_depths,
		d_cov3Ds,
		d_colors,
		d_conic_opacity
		);
}

void FORWARD::renderJVP(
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
	float* d_out_depth)
{
	renderJVPCUDA<NUM_CHANNELS> << <grid, block >> > (
		ranges,
		point_list,
		W, H,
		points_xy_image,
		d_means2D,
		features,
		d_colors,
		depths,
		d_depths,
		conic_opacity,
		d_conic_opacity,
		bg_color,
		d_out_color,
		d_out_depth);
}
