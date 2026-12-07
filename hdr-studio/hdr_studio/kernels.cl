// OpenCL kernels of HDR Studio.
//
// merge_hdr          merge the exposures into one HDR image (optional ghost rejection)
// reduce_luminance   partial results needed by the tone mapping
// tonemap_reinhard   global Reinhard tone mapping and display encoding

// ---------------------------------------------------------------------------
// merge_hdr: one work-item per PIXEL, so that all three colour channels of a
// pixel get the same ghost decision.
//   images : [exposure][pixel][channel], float in 0..1
//   lut    : 256 numbers that turn an 8-bit pixel value into linear light
//   tau    : ghost sensitivity (a lower value rejects more exposures)
// ghost_mask holds 255 * (rejected exposures) / (other exposures).
// dominant holds the index of the exposure with the largest weight.
// ---------------------------------------------------------------------------
__kernel void merge_hdr(__global const float* images,
                        __global const float* times,
                        __global const float* lut,
                        const int n_images,
                        const int n_pixels,
                        const int ref_index,
                        const float tau,
                        const int use_ghost,
                        __global float* hdr,
                        __global uchar* ghost_mask,
                        __global uchar* dominant)
{
    int p = get_global_id(0);
    if (p >= n_pixels) return;
    int n_values = n_pixels * 3;

    // radiance and weight of the reference exposure at this pixel
    float ref_w[3];
    float ref_rad[3];
    for (int c = 0; c < 3; c++) {
        float v = images[ref_index * n_values + 3 * p + c];
        ref_w[c] = 1.0f - fabs(2.0f * v - 1.0f);
        ref_rad[c] = lut[(int)(v * 255.0f + 0.5f)] / times[ref_index];
    }

    float num[3] = {0.0f, 0.0f, 0.0f};
    float den[3] = {0.0f, 0.0f, 0.0f};
    float best_total = -1.0f;
    int best_k = ref_index;
    int rejected = 0;

    for (int k = 0; k < n_images; k++) {
        float w[3];
        float rad[3];
        for (int c = 0; c < 3; c++) {
            float v = images[k * n_values + 3 * p + c];
            w[c] = 1.0f - fabs(2.0f * v - 1.0f);
            rad[c] = lut[(int)(v * 255.0f + 0.5f)] / times[k];
        }

        // ghost test: skipped where the reference pixel itself is too dark or
        // too bright to be trusted
        int skip = 0;
        if (use_ghost != 0 && k != ref_index) {
            for (int c = 0; c < 3; c++) {
                if (ref_w[c] > 0.1f && w[c] > 0.1f) {
                    float d = fabs(log(rad[c] + 1e-6f) - log(ref_rad[c] + 1e-6f));
                    if (d > tau) skip = 1;
                }
            }
        }
        if (skip != 0) {
            rejected += 1;
            continue;
        }

        float total = 0.0f;
        for (int c = 0; c < 3; c++) {
            float weight = w[c] + 1e-3f;
            num[c] += weight * rad[c];
            den[c] += weight;
            total += weight;
        }
        if (total > best_total) {
            best_total = total;
            best_k = k;
        }
    }

    for (int c = 0; c < 3; c++) {
        hdr[3 * p + c] = num[c] / den[c];
    }
    int others = (n_images > 1) ? (n_images - 1) : 1;
    ghost_mask[p] = (uchar)((255 * rejected) / others);
    dominant[p] = (uchar)best_k;
}

// ---------------------------------------------------------------------------
// reduce_luminance: each work-group computes a partial sum of log(brightness)
// and a partial maximum of brightness. The host combines the few partial
// results.
// ---------------------------------------------------------------------------
__kernel void reduce_luminance(__global const float* hdr,
                               const int n_pixels,
                               __global float* partial_logsum,
                               __global float* partial_max,
                               __local float* local_sum,
                               __local float* local_max)
{
    int lid = get_local_id(0);
    int gid = get_global_id(0);
    int gsize = get_global_size(0);

    float s = 0.0f;
    float m = 0.0f;

    // each work-item walks over the image in steps of the total work size
    for (int i = gid; i < n_pixels; i += gsize) {
        float b = hdr[3 * i + 0];
        float g = hdr[3 * i + 1];
        float r = hdr[3 * i + 2];
        float lum = 0.0722f * b + 0.7152f * g + 0.2126f * r;
        s += log(1e-6f + lum);
        m = fmax(m, lum);
    }

    local_sum[lid] = s;
    local_max[lid] = m;
    barrier(CLK_LOCAL_MEM_FENCE);

    // tree reduction inside the work-group
    for (int stride = get_local_size(0) / 2; stride > 0; stride >>= 1) {
        if (lid < stride) {
            local_sum[lid] += local_sum[lid + stride];
            local_max[lid] = fmax(local_max[lid], local_max[lid + stride]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0) {
        partial_logsum[get_group_id(0)] = local_sum[0];
        partial_max[get_group_id(0)] = local_max[0];
    }
}

// ---------------------------------------------------------------------------
// tonemap_reinhard: global Reinhard tone mapping, one work-item per pixel.
// ---------------------------------------------------------------------------
__kernel void tonemap_reinhard(__global const float* hdr,
                               const int n_pixels,
                               const float scale,
                               const float white_squared,
                               __global float* out)
{
    int i = get_global_id(0);
    if (i >= n_pixels) return;

    float b = hdr[3 * i + 0];
    float g = hdr[3 * i + 1];
    float r = hdr[3 * i + 2];
    float lum = 0.0722f * b + 0.7152f * g + 0.2126f * r;

    float scaled = scale * lum;
    float mapped = scaled * (1.0f + scaled / white_squared) / (1.0f + scaled);
    float ratio = mapped / fmax(lum, 1e-9f);

    out[3 * i + 0] = pow(clamp(b * ratio, 0.0f, 1.0f), 1.0f / 2.2f);
    out[3 * i + 1] = pow(clamp(g * ratio, 0.0f, 1.0f), 1.0f / 2.2f);
    out[3 * i + 2] = pow(clamp(r * ratio, 0.0f, 1.0f), 1.0f / 2.2f);
}
