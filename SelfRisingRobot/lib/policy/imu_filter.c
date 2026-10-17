#include <math.h>
#include "imu_filter.h"

static void normalize3(float v[3]) {
    float n = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (n > 1e-6f) { v[0] /= n; v[1] /= n; v[2] /= n; }
}

void imu_filter_reset(imu_filter_t *f) {
    f->up[0] = 0.0f; f->up[1] = 0.0f; f->up[2] = 1.0f;
    f->init = 0;
}

void imu_filter_update(imu_filter_t *f, const float gyro[3], const float accel[3],
                       float dt, float tau) {
    float n = sqrtf(accel[0] * accel[0] + accel[1] * accel[1] + accel[2] * accel[2]);
    int acc_ok = (n > IMU_FILTER_ACC_MIN_G && n < IMU_FILTER_ACC_MAX_G);

    if (!f->init) {
        /* first fix only while still: with a long tau a bad fix takes seconds to wash out */
        float w0 = sqrtf(gyro[0] * gyro[0] + gyro[1] * gyro[1] + gyro[2] * gyro[2]);
        if (acc_ok && w0 < IMU_FILTER_INIT_MAX_RAD_S) {
            f->up[0] = accel[0] / n; f->up[1] = accel[1] / n; f->up[2] = accel[2] / n;
            f->init = 1;
        }
        return;
    }

    /* rotate up by -omega*dt (Rodrigues) */
    float w = sqrtf(gyro[0] * gyro[0] + gyro[1] * gyro[1] + gyro[2] * gyro[2]);
    float th = w * dt;
    if (th > 1e-9f) {
        float k[3] = { gyro[0] / w, gyro[1] / w, gyro[2] / w };
        float *u = f->up;
        float c = cosf(th), s = sinf(th);
        float kxu[3] = { k[1] * u[2] - k[2] * u[1], k[2] * u[0] - k[0] * u[2], k[0] * u[1] - k[1] * u[0] };
        float kdu = k[0] * u[0] + k[1] * u[1] + k[2] * u[2];
        float r[3];
        for (int i = 0; i < 3; i++) r[i] = u[i] * c - kxu[i] * s + k[i] * kdu * (1.0f - c);
        u[0] = r[0]; u[1] = r[1]; u[2] = r[2];
    }

    if (acc_ok) {
        float a = dt / tau;
        for (int i = 0; i < 3; i++) f->up[i] = (1.0f - a) * f->up[i] + a * (accel[i] / n);
    }
    normalize3(f->up);
}
