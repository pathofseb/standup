// Standup policy on an ESP32-C3: MPU6050 @ 500 Hz -> imu_filter -> obs[8] @ 50 Hz -> policy -> 2x MG90S.
// obs = up vector, gyro (rad/s), last servo command (rad), all in the sim foot frame (RL/simulation.py).
// Foot frame: x = servo1 hinge, y = servo2 hinge, z = up. act[0] -> servo1 (lower), act[1] -> servo2 (upper).

#include <Arduino.h>
#include <Wire.h>
#include <math.h>
#include "policy.h"
#include "imu_filter.h"

// ---------------------------------------------------------------- config ----
#define DRY_RUN 0              // 1: print obs/act, never drive the servos
#ifndef SERVO_CENTER_MODE
#define SERVO_CENTER_MODE 0    // 1: hold 0 rad; 2: sweep end<->centre; 3: servo sign test
#endif

static const int PIN_SDA = 6;
static const int PIN_SCL = 7;
static const int PIN_SERVO1 = 4;   // lower joint
static const int PIN_SERVO2 = 3;   // upper joint

static const uint32_t CONTROL_HZ = 50;           // sim: 1 kHz physics / frame_skip 20
static const uint32_t PERIOD_US = 1000000UL / CONTROL_HZ;

// 1500 us = 0 rad (straight). Measured travel ~750 us/rad, so +-1.57 rad clamps at ~+-1.33 rad.
static const float SERVO_CENTER_US[2] = {1500.0f, 1500.0f};
static const float SERVO_SIGN[2] = {+1.0f, +1.0f};
static const float SERVO_US_PER_RAD = 750.0f;
static const float SERVO_MIN_US = 500.0f, SERVO_MAX_US = 2500.0f;

// foot = IMU_TO_FOOT * imu. The IMU is mounted rotated 180 deg about z.
static const float IMU_TO_FOOT[3][3] = {
    { -1,  0, 0 },
    {  0, -1, 0 },
    {  0,  0, 1 },
};

// Up-vector filter: shorter tau = more accel error during the get-up, longer = more gyro-bias drift.
static const uint32_t IMU_HZ = 500;
static const uint32_t IMU_PERIOD_US = 1000000UL / IMU_HZ;
static const float FILTER_TAU_S = 5.0f;

static const uint8_t MPU_ADDR = 0x68;
static const float GYRO_LSB_PER_DPS = 32.8f;     // +-1000 deg/s
static const float ACCEL_LSB_PER_G = 16384.0f;   // +-2 g
static const int GYRO_CAL_SAMPLES = 200;         // robot must be still at boot
static const float GYRO_CAL_MAX_DEV = 0.05f;     // rad/s; further from the mean than this = it moved
// At rest, pull the gyro bias towards the raw reading. 0.04 rad/s of bias = 11 deg of tilt at tau 5 s.
static const float BIAS_TRACK_TAU_S = 3.0f;
static const float BIAS_TRACK_MAX_RAD_S = 0.05f;

// ---------------------------------------------------------------- servos ----
#define LEDC_RES_BITS 14
static const uint32_t LEDC_MAX = (1UL << LEDC_RES_BITS) - 1;

static void servo_attach(int pin, int ch) {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
    (void)ch;
    ledcAttach(pin, CONTROL_HZ, LEDC_RES_BITS);
#else
    ledcSetup(ch, CONTROL_HZ, LEDC_RES_BITS);
    ledcAttachPin(pin, ch);
#endif
}

static void servo_write_us(int pin, int ch, float us) {
    us = constrain(us, SERVO_MIN_US, SERVO_MAX_US);
    uint32_t duty = (uint32_t)(us * (float)LEDC_MAX / (float)PERIOD_US + 0.5f);
#if ESP_ARDUINO_VERSION_MAJOR >= 3
    (void)ch;
    ledcWrite(pin, duty);
#else
    (void)pin;
    ledcWrite(ch, duty);
#endif
}

static float rad_to_us(int i, float rad) {
    return SERVO_CENTER_US[i] + SERVO_SIGN[i] * rad * SERVO_US_PER_RAD;
}

// ---------------------------------------------------------------- MPU6050 ---
static void mpu_write(uint8_t reg, uint8_t val) {
    Wire.beginTransmission(MPU_ADDR);
    Wire.write(reg);
    Wire.write(val);
    Wire.endTransmission();
}

// accel in g, gyro in deg/s, IMU axes. false on a bus error.
static bool mpu_read(float accel[3], float gyro[3]) {
    Wire.beginTransmission(MPU_ADDR);
    Wire.write(0x3B);                                  // ACCEL_XOUT_H
    if (Wire.endTransmission(false) != 0) return false;
    if (Wire.requestFrom((int)MPU_ADDR, 14) != 14) return false;
    int16_t raw[7];
    for (int i = 0; i < 7; i++) {
        raw[i] = (int16_t)((Wire.read() << 8) | Wire.read());
    }
    for (int i = 0; i < 3; i++) {
        accel[i] = raw[i] / ACCEL_LSB_PER_G;
        gyro[i] = raw[4 + i] / GYRO_LSB_PER_DPS;        // raw[3] is temperature
    }
    return true;
}

static void i2c_scan_report() {
    const int pairs[][2] = {{8, 9}, {9, 8}, {8, 10}, {10, 8}, {6, 7}, {7, 6}, {4, 5}, {5, 4}};
    for (auto &p : pairs) {
        Wire.end();
        Wire.begin(p[0], p[1]);
        Wire.setClock(100000);
        Serial.printf("  SDA=%d SCL=%d:", p[0], p[1]);
        int n = 0;
        for (uint8_t a = 1; a < 127; a++) {
            Wire.beginTransmission(a);
            if (Wire.endTransmission() == 0) { Serial.printf(" 0x%02X", a); n++; }
        }
        Serial.println(n ? "" : " nothing");
    }
    Wire.end();
}

static bool mpu_init() {
    Wire.begin(PIN_SDA, PIN_SCL);
    Wire.setClock(400000);
    Wire.beginTransmission(MPU_ADDR);
    if (Wire.endTransmission() != 0) return false;
    mpu_write(0x6B, 0x01);   // PWR_MGMT_1: wake, clock = X gyro PLL
    mpu_write(0x1A, 0x03);   // CONFIG: DLPF 44 Hz accel / 42 Hz gyro
    mpu_write(0x1B, 0x10);   // GYRO_CONFIG: +-1000 deg/s
    mpu_write(0x1C, 0x00);   // ACCEL_CONFIG: +-2 g
    delay(100);
    return true;
}

static void remap(const float in[3], float out[3]) {
    for (int r = 0; r < 3; r++) {
        out[r] = IMU_TO_FOOT[r][0] * in[0] + IMU_TO_FOOT[r][1] * in[1] + IMU_TO_FOOT[r][2] * in[2];
    }
}

// ---------------------------------------------------------------- state -----
static float gyro_bias[3] = {0, 0, 0};
static float last_cmd[2] = {0, 0};
static imu_filter_t filt;
static float gyro_foot[3] = {0, 0, 0};   // latest foot-frame gyro sample, rad/s
static float gyro_sum[3] = {0, 0, 0};    // averaged over the 20 ms tick: nulls the 50 Hz servo vibration
static int   gyro_n = 0;
static uint32_t next_imu_us = 0, last_imu_us = 0;
static uint32_t imu_fail = 0;
static uint32_t imu_read_us = 0;

// The policy only rights the base (it thrashes once upright). Flat -> straighten -> hold;
// tipped for REACT_DELAY_MS -> policy again. Boots in HOLD.
enum Mode { RIGHTING, STRAIGHTEN, HOLD };
static Mode mode = HOLD;
static const float FLAT_UP_Z = 0.95f;
static const float TIPPED_UP_Z = 0.90f;
static const int   FLAT_TICKS = 5;             // 100 ms flat before straightening
static const uint32_t REACT_DELAY_MS = 1000;
static const float SERVO_MAX_RATE_RAD_S = 3.0f; // slew limit on everything sent to the servos; obs[6..7] see the slewed value
static int flat_ticks = 0;
static bool tipped = false;
static uint32_t tipped_since_ms = 0;
static float cmd[2] = {0, 0};                  // sent to the servos (slewed)
static float target[2] = {0, 0};
static const char *mode_name[] = {"RIGHTING", "STRAIGHTEN", "HOLD"};
static float obs[POLICY_OBS_DIM];
static float act[POLICY_ACT_DIM];
static uint32_t next_tick_us = 0;
static uint32_t tick = 0;

void setup() {
    Serial.begin(115200);
    delay(500);
    Serial.printf("standup policy  obs=%d hid=%d act=%d  DRY_RUN=%d\n",
                  POLICY_OBS_DIM, POLICY_HID, POLICY_ACT_DIM, DRY_RUN);

    servo_attach(PIN_SERVO1, 0);
    servo_attach(PIN_SERVO2, 1);
#if SERVO_CENTER_MODE == 1 || SERVO_CENTER_MODE == 2
    servo_write_us(PIN_SERVO1, 0, rad_to_us(0, 0.0f));
    servo_write_us(PIN_SERVO2, 1, rad_to_us(1, 0.0f));
    servo_write_us(PIN_SERVO1, 0, rad_to_us(0, 0.0f));
    servo_write_us(PIN_SERVO2, 1, rad_to_us(1, 0.0f));
    while (true) {
#if SERVO_CENTER_MODE == 2
        Serial.printf("SERVO SWEEP: both -> %.0f us (GPIO %d, GPIO %d)\n", SERVO_MIN_US, PIN_SERVO1, PIN_SERVO2);
        servo_write_us(PIN_SERVO1, 0, SERVO_MIN_US);
        servo_write_us(PIN_SERVO2, 1, SERVO_MIN_US);
        delay(2000);
        Serial.printf("SERVO SWEEP: both -> %.0f us\n", SERVO_MAX_US);
        servo_write_us(PIN_SERVO1, 0, SERVO_MAX_US);
        servo_write_us(PIN_SERVO2, 1, SERVO_MAX_US);
        delay(2000);
        servo_write_us(PIN_SERVO1, 0, rad_to_us(0, 0.0f));
        servo_write_us(PIN_SERVO2, 1, rad_to_us(1, 0.0f));
#endif
        Serial.printf("SERVO CENTER MODE: holding centre (%.0f / %.0f us = 0 rad).\n",
                      SERVO_CENTER_US[0], SERVO_CENTER_US[1]);
        delay(2000);
    }
#endif
#if !DRY_RUN
    servo_write_us(PIN_SERVO1, 0, rad_to_us(0, 0.0f));   // straight line first
    servo_write_us(PIN_SERVO2, 1, rad_to_us(1, 0.0f));
#endif

    if (!mpu_init()) {
        Serial.println("MPU6050 not found on I2C -- check wiring/addr. Scanning:");
        i2c_scan_report();
        Serial.println("Halting.");
        while (true) delay(1000);
    }

    // Gyro bias: average while still; retry if any sample strays (robot was handled).
    static float g_buf[GYRO_CAL_SAMPLES][3];
    for (int attempt = 1; ; attempt++) {
        float a[3], g[3], mean[3] = {0, 0, 0};
        int n = 0;
        for (int i = 0; i < GYRO_CAL_SAMPLES; i++) {
            if (mpu_read(a, g)) {
                for (int k = 0; k < 3; k++) { g_buf[n][k] = g[k]; mean[k] += g[k]; }
                n++;
            }
            delay(5);
        }
        if (n == 0) { Serial.println("gyro cal: no samples"); continue; }
        for (int k = 0; k < 3; k++) mean[k] /= n;
        float max_dev = 0;
        for (int i = 0; i < n; i++)
            for (int k = 0; k < 3; k++) max_dev = max(max_dev, fabsf(g_buf[i][k] - mean[k]));
        float max_dev_rad = max_dev * (float)(M_PI / 180.0);
        Serial.printf("gyro cal %d: bias deg/s %.2f %.2f %.2f, max dev %.3f rad/s\n",
                      attempt, mean[0], mean[1], mean[2], max_dev_rad);
        if (max_dev_rad < GYRO_CAL_MAX_DEV || attempt >= 5) {
            for (int k = 0; k < 3; k++) gyro_bias[k] = mean[k];
            break;
        }
        Serial.println("  moved during calibration -- hold still, retrying");
    }

#if BENCH
    {   // soft-float MACs vs expf vs tanhf
        volatile float acc = 0; float x[64]; for (int i = 0; i < 64; i++) x[i] = 0.01f * i;
        uint32_t t0 = micros();
        for (int o = 0; o < 74; o++) for (int i = 0; i < 64; i++) acc += POLICY_W1[(o % 64) * 64 + i] * x[i];
        uint32_t t_mac = micros() - t0;                 // 4736 MACs
        t0 = micros(); for (int i = 0; i < 130; i++) acc += expf(x[i % 64] - 0.3f);
        uint32_t t_exp = micros() - t0;
        t0 = micros(); for (int i = 0; i < 130; i++) acc += tanhf(x[i % 64] - 0.3f);
        uint32_t t_tanh = micros() - t0;
        t0 = micros(); for (int i = 0; i < 130; i++) acc += 1.0f / (x[i % 64] + 1.0f);
        uint32_t t_div = micros() - t0;
        Serial.printf("BENCH cpu %lu MHz: 4736 MAC %lu us, 130 expf %lu us, 130 tanhf %lu us, 130 fdiv %lu us\n",
                      (unsigned long)getCpuFrequencyMhz(), (unsigned long)t_mac, (unsigned long)t_exp,
                      (unsigned long)t_tanh, (unsigned long)t_div);
    }
#endif
    policy_q_init();             // int16 path: float inference is 10 ms on the C3, this is < 1 ms
    imu_filter_reset(&filt);
    delay(2000);                 // time to let go
    next_tick_us = next_imu_us = last_imu_us = micros();
}

static void imu_tick() {
    float a_imu[3], g_imu[3], a_foot[3];
    uint32_t now = micros();
    float dt = (now - last_imu_us) * 1e-6f;
    last_imu_us = now;
    uint32_t t0 = micros();
    if (!mpu_read(a_imu, g_imu)) { imu_fail++; return; }
    imu_read_us = micros() - t0;
    float an = sqrtf(a_imu[0] * a_imu[0] + a_imu[1] * a_imu[1] + a_imu[2] * a_imu[2]);
    bool still = filt.init && an > 0.95f && an < 1.05f;
    for (int k = 0; k < 3; k++) {
        g_imu[k] = (g_imu[k] - gyro_bias[k]) * (float)(M_PI / 180.0);
        if (fabsf(g_imu[k]) > BIAS_TRACK_MAX_RAD_S) still = false;
    }
    if (still) {
        float a = dt / BIAS_TRACK_TAU_S;
        for (int k = 0; k < 3; k++) gyro_bias[k] += a * g_imu[k] * (float)(180.0 / M_PI);
    }
    remap(a_imu, a_foot);
    remap(g_imu, gyro_foot);
    for (int k = 0; k < 3; k++) gyro_sum[k] += gyro_foot[k];
    gyro_n++;
    imu_filter_update(&filt, gyro_foot, a_foot, dt, FILTER_TAU_S);
}

void loop() {
    uint32_t now = micros();

    if ((int32_t)(now - next_imu_us) >= 0) {
        next_imu_us += IMU_PERIOD_US;
        imu_tick();
    }

    if ((int32_t)(now - next_tick_us) < 0) return;
    next_tick_us += PERIOD_US;
    if ((int32_t)(micros() - next_tick_us) > 0) {
        Serial.println("overrun");
        next_tick_us = micros() + PERIOD_US;
    }
    if (!filt.init) {            // needs one still ~1 g sample first
        if (++tick % 50 == 0) Serial.println("waiting for IMU filter init (hold the robot still)");
        return;
    }

    for (int k = 0; k < 3; k++) obs[k] = filt.up[k];
    for (int k = 0; k < 3; k++) obs[3 + k] = gyro_n ? gyro_sum[k] / gyro_n : gyro_foot[k];
    for (int k = 0; k < 3; k++) gyro_sum[k] = 0;
    gyro_n = 0;
    obs[6] = last_cmd[0];
    obs[7] = last_cmd[1];

    uint32_t t0 = micros();
    policy_forward_q(obs, act);
    uint32_t dt = micros() - t0;

#if SERVO_CENTER_MODE == 3
    // Servo sign test: hold the robot by the top arm. With the top fixed the sim expects
    // servo1 +0.5 -> foot up_y -0.48, servo2 +0.5 -> foot up_x +0.48.
    {
        static const float seq[8][2] = {{0, 0}, {1, 0}, {0, 0}, {-1, 0}, {0, 0}, {0, 1}, {0, 0}, {0, -1}};
        int phase = (int)((millis() / 4000) % 8);
        act[0] = seq[phase][0];
        act[1] = seq[phase][1];
        servo_write_us(PIN_SERVO1, 0, rad_to_us(0, act[0]));
        servo_write_us(PIN_SERVO2, 1, rad_to_us(1, act[1]));
    }
#else
    float up_z = obs[2];
    switch (mode) {
    case RIGHTING:
        target[0] = act[0];
        target[1] = act[1];
        flat_ticks = (up_z > FLAT_UP_Z) ? flat_ticks + 1 : 0;
        if (flat_ticks >= FLAT_TICKS) { mode = STRAIGHTEN; Serial.println("-> STRAIGHTEN"); }
        break;
    case STRAIGHTEN:
        target[0] = target[1] = 0.0f;
        if (cmd[0] == 0.0f && cmd[1] == 0.0f) { mode = HOLD; tipped = false; Serial.println("-> HOLD"); }
        break;
    case HOLD:
        target[0] = target[1] = 0.0f;
        if (up_z < TIPPED_UP_Z) {
            if (!tipped) { tipped = true; tipped_since_ms = millis(); }
            else if (millis() - tipped_since_ms >= REACT_DELAY_MS) {
                mode = RIGHTING; flat_ticks = 0; tipped = false;
                Serial.println("-> RIGHTING (tipped)");
            }
        } else {
            tipped = false;
        }
        break;
    }
    {   // slew limit
        float step = SERVO_MAX_RATE_RAD_S * (PERIOD_US * 1e-6f);
        for (int i = 0; i < 2; i++) {
            float d = target[i] - cmd[i];
            cmd[i] += constrain(d, -step, step);
            if (fabsf(target[i] - cmd[i]) < 1e-4f) cmd[i] = target[i];
        }
    }
    float pol[2] = {act[0], act[1]};
    act[0] = cmd[0];
    act[1] = cmd[1];
#if !DRY_RUN
    servo_write_us(PIN_SERVO1, 0, rad_to_us(0, cmd[0]));
    servo_write_us(PIN_SERVO2, 1, rad_to_us(1, cmd[1]));
#endif
#endif
    last_cmd[0] = act[0];
    last_cmd[1] = act[1];

    if (++tick % 10 == 0) {      // 5 Hz telemetry
        Serial.printf("up %+.2f %+.2f %+.2f  gyro %+6.2f %+6.2f %+6.2f  act %+.2f %+.2f  pol %+.2f %+.2f  %s  bias %+.2f %+.2f %+.2f  (policy %lu us, imu %lu us, fails %lu)\n",
                      obs[0], obs[1], obs[2], obs[3], obs[4], obs[5], act[0], act[1],
#if SERVO_CENTER_MODE == 3
                      act[0], act[1],
#else
                      pol[0], pol[1],
#endif
#if SERVO_CENTER_MODE == 3
                      "SIGNTEST",
#else
                      mode_name[mode],
#endif
                      gyro_bias[0], gyro_bias[1], gyro_bias[2],
                      (unsigned long)dt, (unsigned long)imu_read_us, (unsigned long)imu_fail);
    }
}
