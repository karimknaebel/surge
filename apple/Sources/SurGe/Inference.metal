// PyTorch's antialiased bilinear filter widens when reducing the image.
kernel void resizeAxis(device const float* src, device float* dst, constant int* shape,
                       uint i [[thread_position_in_grid]]) {
    int from = shape[0], to = shape[1], stride = shape[2];
    float scale = float(from) / to, radius = max(scale, 1.f);
    float center = (i / stride % to + 0.5f) * scale;
    int start = max(0, int(center - radius + 0.5f));
    int end = min(from, int(center + radius + 0.5f));
    int offset = i / stride / to * from * stride + i % stride;
    float sum = 0, weight = 0;
    for (int j = start; j < end; ++j) {
        float w = max(0.f, 1 - abs((j + 0.5f - center) / radius));
        sum += w * src[offset + j * stride];
        weight += w;
    }
    dst[i] = sum / weight;
}

// Every encoder input width, including the 588-element image patch, is a multiple of four.
kernel void transposeWeights(device const Real* src, device Real* dst, constant int* shape,
                             uint i [[thread_position_in_grid]]) {
    int w = shape[0], h = shape[1];
    int x = i / (4 * h) * 4 + i % 4, y = i / 4 % h;
    dst[x * h + y] = src[y * w + x];
}

kernel void patches(device const float* rgb, device const float* mean, device const float* stddev,
                    device Real* dst, constant int& width, uint i [[thread_position_in_grid]]) {
    int c = i / 196 % 3, patch = i / 588;
    int x = patch % width * 14 + i % 14, y = patch / width * 14 + i / 14 % 14;
    dst[i] = (rgb[(y * width * 14 + x) * 3 + c] - mean[c]) / stddev[c];
}

float cubic(float x) {
    x = abs(x);
    return x <= 1 ? ((1.25f * x - 2.25f) * x) * x + 1
                  : ((-0.75f * x + 3.75f) * x - 6) * x + 3;
}

kernel void position(device const Real* tokens, device const float* cls, device const float* pos,
                     device float* dst, device const Real* bias, constant int* size, uint i [[thread_position_in_grid]]) {
    if (i < 1024) {
        dst[i] = cls[i] + pos[i];
        return;
    }
    int w = size[0], h = size[1], p = i / 1024 - 1;
    if (w == 37 && h == 37) {
        dst[i] = float(tokens[i - 1024] + bias[i % 1024]) + pos[i];
        return;
    }
    // DINOv2 uses a 0.1-token offset in both bicubic scale factors.
    float2 xy = (float2(p % w, p / w) + 0.5f) * (37.f / (float2(w, h) + 0.1f)) - 0.5f;
    int2 base = int2(floor(xy));
    float value = 0;
    for (int y = base.y - 1; y <= base.y + 2; ++y) {
        for (int x = base.x - 1; x <= base.x + 2; ++x) {
            int index = clamp(y, 0, 36) * 37 + clamp(x, 0, 36) + 1;
            value += pos[1024 * index + i % 1024] * cubic(xy.x - x) * cubic(xy.y - y);
        }
    }
    dst[i] = float(tokens[i - 1024] + bias[i % 1024]) + value;
}

kernel void bias(device float* x, device const float* b, constant int& channels,
                 uint i [[thread_position_in_grid]]) {
    x[i] += b[i % channels];
}

kernel void castInput(device const float* src, device Real* dst, uint i [[thread_position_in_grid]]) {
    dst[i] = Real(src[i]);
}

kernel void residual(device float* x, device const Real* y, device const Real* bias,
                     device Real* next, constant int* shape, uint i [[thread_position_in_grid]]) {
    int j = shape[1] + i;
    x[j] += float(y[i] + bias[i % shape[0]]);
    if (sizeof(Real) == 2) next[j] = Real(x[j]);
}

kernel void layerScale(device float* x, device const Real* y, device const float* gamma,
                       device const Real* bias, uint i [[thread_position_in_grid]]) {
    x[i] += float(y[i] + bias[i % 1024]) * gamma[i % 1024];
}

kernel void accumulate(device Real* x, device const Real* y, device const Real* bias,
                       constant int& index, uint i [[thread_position_in_grid]]) {
    Real value = y[i] + bias[i % 1024];
    x[i] = index == 0 ? value : x[i] + value;
}

kernel void gelu(device Real* data, device const Real* bias, uint i [[thread_position_in_grid]]) {
    // Abramowitz and Stegun 7.1.26, erf(x / sqrt(2)).
    float x = float(data[i] + bias[i % 4096]), t = 1 / (1 + 0.23164189f * abs(x));
    float poly = ((((1.061405429f*t - 1.453152027f)*t + 1.421413741f)*t
                   - 0.284496736f)*t + 0.254829592f)*t;
    data[i] = Real(0.5f * x * (1 + sign(x) * (1 - poly * exp(-0.5f*x*x))));
}

kernel void relu(device Real* x, device const Real* bias, constant int& channels,
                 uint i [[thread_position_in_grid]]) {
    x[i] = max(x[i] + bias[i % channels], Real(0));
}

// Stream the 256 hidden channels through registers, eight at a time.
kernel void decoderMLP(device float* residual, device half* input,
                       device const half* up, device const half* upBias,
                       device const half* down, device const half* downBias,
                       constant int& offset, uint i [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    int base = offset + (i / 32) * 16 * 64;
    int2 rc = matrix_coords(lane);
    simdgroup_half8x8 x[2][8];
    simdgroup_float8x8 out[2][8];
    for (int r = 0; r < 2; ++r) {
        for (int d = 0; d < 8; ++d) {
            simdgroup_load(x[r][d], input + base + r * 8 * 64 + d * 8, 64);
            out[r][d] = simdgroup_float8x8(0.f);
        }
    }
    #pragma clang loop unroll(disable)
    for (int j = 0; j < 256; j += 8) {
        simdgroup_float8x8 z[2] = {simdgroup_float8x8(0.f), simdgroup_float8x8(0.f)};
        for (int d = 0; d < 8; ++d) {
            simdgroup_half8x8 w;
            simdgroup_load(w, up + j * 64 + d * 8, 64, ulong2(0), true);
            for (int r = 0; r < 2; ++r) simdgroup_multiply_accumulate(z[r], x[r][d], w, z[r]);
        }
        simdgroup_half8x8 hidden[2];
        for (int r = 0; r < 2; ++r) {
            for (int t = 0; t < 2; ++t) {
                half value = half(z[r].thread_elements()[t]) + upBias[j + rc.y + t];
                hidden[r].thread_elements()[t] = max(half(0), value);
            }
        }
        for (int d = 0; d < 8; ++d) {
            simdgroup_half8x8 w;
            simdgroup_load(w, down + d * 8 * 256 + j, 256, ulong2(0), true);
            for (int r = 0; r < 2; ++r) simdgroup_multiply_accumulate(out[r][d], hidden[r], w, out[r][d]);
        }
    }
    for (int r = 0; r < 2; ++r) {
        for (int d = 0; d < 8; ++d) {
            for (int t = 0; t < 2; ++t) {
                int channel = 8 * d + rc.y + t;
                int idx = base + (8 * r + rc.x) * 64 + channel;
                residual[idx] += float(half(out[r][d].thread_elements()[t]) + downBias[channel]);
                input[idx] = half(residual[idx]);
            }
        }
    }
}

kernel void layerNorm(device const float* x, device const float* gamma, device const float* beta,
                      device Real* dst, uint i [[thread_position_in_grid]]) {
    int base = i / 32 * 1024, lane = i % 32;
    float sum = 0, variance = 0;
    for (int j = lane; j < 1024; j += 32) sum += x[base + j];
    float mean = simd_sum(sum) / 1024;
    for (int j = lane; j < 1024; j += 32) {
        float d = x[base + j] - mean;
        variance += d * d;
    }
    float inv = rsqrt(simd_sum(variance) / 1024 + 1e-6f);
    for (int j = lane; j < 1024; j += 32)
        dst[base + j] = (x[base + j] - mean) * inv * gamma[j] + beta[j];
}

kernel void splitHeads(device const Real* qkv, device Real* q, device Real* k, device Real* v,
                       device const Real* bias, constant int& count, uint i [[thread_position_in_grid]]) {
    int j = (i / 64 % 16 * count + i / 1024) * 64 + i % 64;
    int src = i / 1024 * 3072 + i % 1024;
    q[j] = qkv[src] + bias[i % 1024];
    k[j] = qkv[src + 1024] + bias[i % 1024 + 1024];
    v[j] = qkv[src + 2048] + bias[i % 1024 + 2048];
}

kernel void mergeHeads(device const Real* src, device Real* dst, constant int& count,
                       uint i [[thread_position_in_grid]]) {
    dst[i] = src[(i / 64 % 16 * count + i / 1024) * 64 + i % 64];
}

kernel void softmax(device Real* scores, constant int* shape, uint i [[thread_position_in_grid]]) {
    int count = shape[0];
    device Real* row = scores + i / 32 * shape[1];
    float peak = -INFINITY, sum = 0;
    for (int j = i % 32; j < count; j += 32) peak = max(peak, float(row[j]));
    peak = simd_max(peak);
    for (int j = i % 32; j < count; j += 32) {
        float p = exp(float(row[j]) - peak);
        row[j] = Real(p);
        sum += p;
    }
    sum = simd_sum(sum);
    for (int j = i % 32; j < count; j += 32) row[j] = Real(float(row[j]) / sum);
}

float2 uv(int p, constant int* shape) {
    int w = shape[0], h = shape[1];
    return ((float2(p % w, p / w) + 0.5f) * 2 / float2(w, h) - 1) * normalize(float2(shape[2], shape[3]));
}

kernel void viewPlane(device const Real* features, device float* dst,
                      constant int* shape, uint i [[thread_position_in_grid]]) {
    int p = i / 1026, j = i % 1026;
    if (j < 1024) {
        dst[i] = float(features[(p + 1) * 1024 + j]); // Skip the class token.
    } else {
        dst[i] = uv(p, shape)[j - 1024];
    }
}

kernel void addUV(device float* x, device const float2* weights, device const float* bias,
                  constant int* shape, uint i [[thread_position_in_grid]]) {
    int c = shape[4], j = i % c;
    x[i] += dot(uv(i / c, shape), weights[j]) + bias[j];
}

Real2 normalizePair(Real2 input, float2 gamma, float2 beta) {
    float2 x = float2(input);
    x -= simd_sum(x.x + x.y) / 64;
    x *= rsqrt(simd_sum(dot(x, x)) / 64 + 1e-6f);
    return Real2(x * gamma + beta);
}

kernel void normRotary(device Real2* qkv, device const Real2* bias,
                       device const float2* qWeight, device const float2* qBias,
                       device const float2* kWeight, device const float2* kBias,
                       constant int* shape, uint i [[thread_position_in_grid]]) {
    i += shape[2];
    int w = shape[0], c = shape[1] / 2, p = i / c, lane = i % 32;
    int j = p * 2 * c + i;
    Real2 q = normalizePair(qkv[j] + bias[i % c], qWeight[lane], qBias[lane]);
    Real2 k = normalizePair(qkv[j + c] + bias[i % c + c], kWeight[lane], kBias[lane]);
    float angle = (lane < 16 ? p / w : p % w) / pow(9.f / M_PI_F, float(lane % 16) / 16);
    Real s = Real(sin(angle)), t = Real(cos(angle));
    qkv[j] = q * t + Real2(-q.y, q.x) * s;
    qkv[j + c] = k * t + Real2(-k.y, k.x) * s;
    qkv[j + 2 * c] += bias[i % c + 2 * c];
}

// Unpack the four subpixels and replicate the one-pixel border for the 3x3 convolution.
kernel void unpackPadded(device const float* src, device const float* b, device float* dst,
                         constant int* shape, uint i [[thread_position_in_grid]]) {
    int w = shape[0], h = shape[1], c = shape[2], p = i / c;
    int x = clamp(p % (w + 2) - 1, 0, w - 1);
    int y = clamp(p / (w + 2) - 1, 0, h - 1);
    int channel = i % c;
    int parent = y / 2 * (w / 2) + x / 2;
    dst[i] = src[(parent * c + channel) * 4 + y % 2 * 2 + x % 2] + b[channel];
}
