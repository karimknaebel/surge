#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Each lane owns two adjacent columns of an Apple SIMD-group 8x8 matrix.
inline int2 matrix_coords(uint lane) {
    return int2(((lane >> 2) & 4) + ((lane >> 1) & 3), ((lane >> 1) & 4) + ((lane & 1) << 1));
}

template <bool transpose, typename Scalar>
inline simdgroup_matrix<S, 8, 8> load_block(const device Scalar* src, constant long* strides,
                                           int2 rc, int width, int channel) {
    simdgroup_matrix<S, 8, 8> block;
    if constexpr (DIRECT_LOAD) {
        simdgroup_load(block, src + channel, strides[2], ulong2(0), transpose);
    } else {
        // BF16 needs conversion to float. Narrow rows and strided channels need individual loads.
        for (int t = 0; t < 2; ++t) {
            int x = min(transpose ? rc.y + t : rc.x, width - 1);
            int d = transpose ? rc.x : rc.y + t;
            block.thread_elements()[t] = src[x * strides[2] + (channel + d) * strides[4]];
        }
    }
    return block;
}

kernel void attention(
    device const T* q,
    device const T* k,
    device const T* v,
    device T* out,
    constant long& h,
    constant long& w,
    constant long& heads,
    constant float& scale,
    constant long* qs,
    constant long* ks,
    constant long* vs,
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    // Eight neighboring queries cover KW + 7 columns, in groups of eight.
    constexpr int tiles = (KW + 7 + 7) / 8;
    constexpr int blocks = KH * tiles;
    const int x = group.x * 8, y = group.y;
    const int batch = group.z / heads, head = group.z % heads;
    const int sy = clamp(y - KH / 2, 0, int(h) - KH);
    const int sx = clamp(x - KW / 2, 0, max(0, int(w) - tiles * 8));
    const int2 rc = matrix_coords(lane);
    const int qx = min(x + rc.x, int(w) - 1);
    const int wx = clamp(qx - KW / 2, 0, int(w) - KW) - sx;
    q += batch * qs[0] + y * qs[1] + qx * qs[2] + head * qs[3];
    k += batch * ks[0] + sy * ks[1] + sx * ks[2] + head * ks[3];
    v += batch * vs[0] + sy * vs[1] + sx * vs[2] + head * vs[3];

    simdgroup_matrix<S, 8, 8> query[D / 8];
    const long stride = DIRECT_LOAD ? 1 : qs[4];
    for (int d = 0; d < D / 8; ++d) {
        query[d].thread_elements()[0] = q[(8 * d + rc.y) * stride];
        query[d].thread_elements()[1] = q[(8 * d + rc.y + 1) * stride];
    }
    float2 scores[blocks];
    float maximum = -INFINITY;
    for (int j = 0; j < blocks; ++j) {
        simdgroup_float8x8 dot(0.f);
        int col = min((j % tiles) * 8, max(0, int(w) - 8));
        const device T* keys = k + (j / tiles) * ks[1] + col * ks[2];
        for (int d = 0; d < D / 8; ++d) {
            auto key = load_block<true>(keys, ks, rc, int(w), d * 8);
            simdgroup_multiply_accumulate(dot, query[d], key, dot);
        }
        // Narrow images may need overlapping loads. Count each key once.
        int2 cols = col + rc.y + int2(0, 1);
        bool2 valid = (cols >= (j % tiles) * 8) & (uint2(cols - wx) < uint(KW));
        float2 s = float2(dot.thread_elements()[0], dot.thread_elements()[1]) * scale;
        scores[j] = select(float2(-INFINITY), s, valid);
        maximum = max(maximum, max(scores[j].x, scores[j].y));
    }

    // Lane bits 0 and 3 select the four pairs in one row.
    maximum = max(maximum, simd_shuffle_xor(maximum, 1));
    maximum = max(maximum, simd_shuffle_xor(maximum, 8));
    float sum = 0;
    for (int j = 0; j < blocks; ++j) {
        scores[j] = exp(scores[j] - maximum);
        sum += scores[j].x + scores[j].y;
    }
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 8);

    simdgroup_float8x8 acc[D / 8];
    for (int d = 0; d < D / 8; ++d) acc[d] = simdgroup_float8x8(0.f);
    for (int j = 0; j < blocks; ++j) {
        simdgroup_float8x8 p;
        p.thread_elements()[0] = scores[j].x / sum;
        p.thread_elements()[1] = scores[j].y / sum;
        int col = min((j % tiles) * 8, max(0, int(w) - 8));
        const device T* values = v + (j / tiles) * vs[1] + col * vs[2];
        for (int d = 0; d < D / 8; ++d) {
            auto value = load_block<false>(values, vs, rc, int(w), d * 8);
            simdgroup_multiply_accumulate(acc[d], p, value, acc[d]);
        }
    }
    if (x + rc.x < w) {
        out += (((batch * h + y) * w + qx) * heads + head) * D + rc.y;
        for (int d = 0; d < D / 8; ++d) {
            out[8 * d] = T(acc[d].thread_elements()[0]);
            out[8 * d + 1] = T(acc[d].thread_elements()[1]);
        }
    }
}
