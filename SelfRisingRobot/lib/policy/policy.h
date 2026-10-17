/* C inference for the PPO actor. Shapes and weights come from policy_weights.h (generated). */
#ifndef POLICY_H
#define POLICY_H

#include "policy_weights.h"

#ifdef __cplusplus
extern "C" {
#endif

/* obs: raw values in the sim's layout (up[3], gyro[3], last_cmd[2]). act: servo targets, rad, clipped. */
void policy_forward(const float *obs, float *act);

#ifdef __cplusplus
}
#endif
#endif

/* int16 path for MCUs without an FPU (C3: 10 ms float, < 1 ms int). policy_q_init() quantises the
 * weights and builds a tanh table (~10 kB RAM); policy_forward_q() matches to ~1e-3 rad. */
#ifdef __cplusplus
extern "C" {
#endif
void policy_q_init(void);
void policy_forward_q(const float *obs, float *act);
#ifdef __cplusplus
}
#endif
