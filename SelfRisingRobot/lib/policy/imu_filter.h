/* Complementary filter for the world "up" vector in the sensor frame: gyro integration,
 * slow accelerometer correction (time constant tau) only while |accel| is near 1 g.
 * Shared by the firmware and the sim test (eval_imu_obs.py, via ctypes). */
#ifndef IMU_FILTER_H
#define IMU_FILTER_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float up[3];     /* unit vector, world +z expressed in the sensor frame */
    int   init;      /* 0 until the first valid accelerometer sample */
} imu_filter_t;

#define IMU_FILTER_ACC_MIN_G 0.5f        /* accel trusted only inside this band */
#define IMU_FILTER_ACC_MAX_G 1.5f
#define IMU_FILTER_INIT_MAX_RAD_S 0.1f   /* first fix only while this still */

void imu_filter_reset(imu_filter_t *f);

/* gyro: rad/s, accel: in units of g, both in the same (sensor) frame.
 * dt: seconds since the previous call. tau: accel time constant, seconds. */
void imu_filter_update(imu_filter_t *f, const float gyro[3], const float accel[3],
                       float dt, float tau);

#ifdef __cplusplus
}
#endif
#endif
