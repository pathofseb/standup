#include <math.h>
#include "policy.h"

/* tanh via one expf: the ESP32-C3 has no FPU and newlib's tanhf is several
 * times slower than expf. Exact to float precision for |x| < 9. */
static float fast_tanh(float x) {
    if (x > 9.0f) return 1.0f;
    if (x < -9.0f) return -1.0f;
    float e = expf(2.0f * x);
    return 1.0f - 2.0f / (e + 1.0f);
}

static float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

/* y[out] = tanh?(W[out][in] . x[in] + b[out]) */
static void dense(const float *W, const float *b, const float *x, float *y,
                  int n_in, int n_out, int apply_tanh) {
    for (int o = 0; o < n_out; o++) {
        const float *row = W + o * n_in;
        float acc = b[o];
        for (int i = 0; i < n_in; i++) acc += row[i] * x[i];
        y[o] = apply_tanh ? fast_tanh(acc) : acc;
    }
}

void policy_forward(const float *obs, float *act) {
    float x[POLICY_OBS_DIM], h0[POLICY_HID], h1[POLICY_HID];

    /* VecNormalize: (obs - mean) / sqrt(var + eps), clipped. */
    for (int i = 0; i < POLICY_OBS_DIM; i++) {
        float z = (obs[i] - POLICY_OBS_MEAN[i]) / sqrtf(POLICY_OBS_VAR[i] + POLICY_OBS_EPS);
        x[i] = clampf(z, -POLICY_OBS_CLIP, POLICY_OBS_CLIP);
    }
    dense(POLICY_W0, POLICY_B0, x,  h0, POLICY_OBS_DIM, POLICY_HID, 1);
    dense(POLICY_W1, POLICY_B1, h0, h1, POLICY_HID,     POLICY_HID, 1);
    dense(POLICY_W2, POLICY_B2, h1, act, POLICY_HID,    POLICY_ACT_DIM, 0);

    /* SB3 predict(deterministic=True) on a Box space clips the mean action. */
    for (int i = 0; i < POLICY_ACT_DIM; i++)
        act[i] = clampf(act[i], POLICY_ACT_LOW, POLICY_ACT_HIGH);
}

/* ======================= fixed-point implementation ======================= */
#include <stdint.h>

#define Q_IN_SHIFT   11          /* layer-0 input: Q11, covers the +-10 obs clip */
#define Q_ACT_SHIFT  15          /* hidden activations: Q15 in [-1, 1] */
#define Q_PRE_SHIFT  12          /* pre-activations: Q12, clamped to +-8 */
#define Q_PRE_MAX    (8 * 4096 - 1)
#define TANH_LUT_N   4097        /* tanh over [-8, 8] in steps of 1/256 */

static int16_t W0q[POLICY_HID * POLICY_OBS_DIM];
static int16_t W1q[POLICY_HID * POLICY_HID];
static int16_t W2q[POLICY_ACT_DIM * POLICY_HID];
static int32_t B0q[POLICY_HID], B1q[POLICY_HID];      /* Q12 */
static int64_t M0, M1;            /* acc -> Q12 multipliers, Q32 */
static float   S2;                /* acc -> float for the output layer */
static int16_t tanh_lut[TANH_LUT_N];

static float quantize_layer(const float *W, int16_t *Wq, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; i++) if (fabsf(W[i]) > s) s = fabsf(W[i]);
    if (s == 0.0f) s = 1.0f;
    for (int i = 0; i < n; i++) {
        float v = W[i] / s * 32767.0f;
        Wq[i] = (int16_t)(v >= 0 ? v + 0.5f : v - 0.5f);
    }
    return s;
}

void policy_q_init(void) {
    float s0 = quantize_layer(POLICY_W0, W0q, POLICY_HID * POLICY_OBS_DIM);
    float s1 = quantize_layer(POLICY_W1, W1q, POLICY_HID * POLICY_HID);
    float s2 = quantize_layer(POLICY_W2, W2q, POLICY_ACT_DIM * POLICY_HID);
    /* real pre = acc * s / (32767 * 2^in_shift) + b ; we want Q12 */
    M0 = (int64_t)((double)s0 / 32767.0 / (1 << Q_IN_SHIFT)  * 4096.0 * 4294967296.0 + 0.5);
    M1 = (int64_t)((double)s1 / 32767.0 / (1 << Q_ACT_SHIFT) * 4096.0 * 4294967296.0 + 0.5);
    S2 = s2 / 32767.0f / (float)(1 << Q_ACT_SHIFT);
    for (int i = 0; i < POLICY_HID; i++) {
        B0q[i] = (int32_t)lroundf(POLICY_B0[i] * 4096.0f);
        B1q[i] = (int32_t)lroundf(POLICY_B1[i] * 4096.0f);
    }
    for (int i = 0; i < TANH_LUT_N; i++) {
        float x = (i - 2048) / 256.0f;
        tanh_lut[i] = (int16_t)lroundf(tanhf(x) * 32767.0f);
    }
}

static inline int16_t tanh_q(int32_t pre_q12) {
    if (pre_q12 >  Q_PRE_MAX) pre_q12 =  Q_PRE_MAX;
    if (pre_q12 < -Q_PRE_MAX) pre_q12 = -Q_PRE_MAX;
    int32_t u = pre_q12 + 8 * 4096;                 /* 0 .. 65534 */
    int32_t i = u >> 4, f = u & 15;                 /* table step = 16 Q12 units = 1/256 */
    int32_t a = tanh_lut[i], b = tanh_lut[i + 1];
    return (int16_t)(a + (((b - a) * f) >> 4));
}

static void dense_q(const int16_t *W, const int32_t *bq, int64_t M, const int16_t *x,
                    int16_t *y, int n_in, int n_out) {
    for (int o = 0; o < n_out; o++) {
        const int16_t *row = W + o * n_in;
        int64_t acc = 0;
        for (int i = 0; i < n_in; i++) acc += (int32_t)row[i] * x[i];
        int32_t pre = (int32_t)((acc * M) >> 32) + bq[o];
        y[o] = tanh_q(pre);
    }
}

void policy_forward_q(const float *obs, float *act) {
    int16_t x[POLICY_OBS_DIM], h0[POLICY_HID], h1[POLICY_HID];
    for (int i = 0; i < POLICY_OBS_DIM; i++) {
        float z = (obs[i] - POLICY_OBS_MEAN[i]) / sqrtf(POLICY_OBS_VAR[i] + POLICY_OBS_EPS);
        z = clampf(z, -POLICY_OBS_CLIP, POLICY_OBS_CLIP) * (float)(1 << Q_IN_SHIFT);
        x[i] = (int16_t)(z >= 0 ? z + 0.5f : z - 0.5f);
    }
    dense_q(W0q, B0q, M0, x,  h0, POLICY_OBS_DIM, POLICY_HID);
    dense_q(W1q, B1q, M1, h0, h1, POLICY_HID,     POLICY_HID);
    for (int o = 0; o < POLICY_ACT_DIM; o++) {
        const int16_t *row = W2q + o * POLICY_HID;
        int64_t acc = 0;
        for (int i = 0; i < POLICY_HID; i++) acc += (int32_t)row[i] * h1[i];
        act[o] = clampf((float)acc * S2 + POLICY_B2[o], POLICY_ACT_LOW, POLICY_ACT_HIGH);
    }
}
