/* Runs the exported SB3 test vectors through policy.c. Build + run: ./run.sh */
#include <stdio.h>
#include <math.h>
#include "policy.h"
#include "policy_vectors.h"

static float max_error(void (*fwd)(const float *, float *), int *worst) {
    float act[POLICY_ACT_DIM], max_err = 0.0f;
    *worst = -1;
    for (int n = 0; n < N_VEC; n++) {
        fwd(VEC_OBS + n * POLICY_OBS_DIM, act);
        for (int a = 0; a < POLICY_ACT_DIM; a++) {
            float err = fabsf(act[a] - VEC_ACT[n * POLICY_ACT_DIM + a]);
            if (err > max_err) { max_err = err; *worst = n; }
        }
    }
    return max_err;
}

int main(void) {
    int w;
    float e_f = max_error(policy_forward, &w);
    printf("float : %d vectors, max |C - SB3| = %.3g (vector %d)\n", N_VEC, e_f, w);
    policy_q_init();
    float e_q = max_error(policy_forward_q, &w);
    printf("int16 : %d vectors, max |C - SB3| = %.3g (vector %d)\n", N_VEC, e_q, w);
    if (e_f > 1e-5f || e_q > 5e-3f) { printf("FAIL\n"); return 1; }
    printf("PASS\n");
    return 0;
}
