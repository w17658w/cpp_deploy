// wt901.cpp — WT901 协议解析与零偏校准实现
#include "wt901.h"

#include <cmath>

int16_t Wt901::s16(const uint8_t* p) {
    uint16_t u = (uint16_t)((p[1] << 8) | p[0]);
    return (int16_t)u;
}

uint8_t Wt901::feed(uint8_t byte) {
    switch (st_) {
        case WAIT_HEAD:
            if (byte == 0x55) { buf_[0] = byte; idx_ = 1; st_ = COLLECT; }
            break;
        case COLLECT:
            buf_[idx_++] = byte;
            if (idx_ >= FRAME_LEN) {   // 收满 11 字节，校验
                uint8_t sum = 0;
                for (int i = 0; i < FRAME_LEN - 1; ++i) sum += buf_[i];
                st_ = WAIT_HEAD;
                if (sum == buf_[FRAME_LEN - 1]) {
                    parseFrame();
                    return buf_[1];
                }
            }
            break;
    }
    return 0;
}

void Wt901::parseFrame() {
    uint8_t type = buf_[1];
    const uint8_t* d = &buf_[2];   // 指向 D1L
    switch (type) {
        case 0x51:  // 加速度（比力）g
            raw_.ax_g = s16(&d[0]) / 32768.0 * accel_range_g_;
            raw_.ay_g = s16(&d[2]) / 32768.0 * accel_range_g_;
            raw_.az_g = s16(&d[4]) / 32768.0 * accel_range_g_;
            got_acc_ = true;
            break;
        case 0x52:  // 角速度 °/s
            raw_.wx_dps = s16(&d[0]) / 32768.0 * gyro_range_dps_;
            raw_.wy_dps = s16(&d[2]) / 32768.0 * gyro_range_dps_;
            raw_.wz_dps = s16(&d[4]) / 32768.0 * gyro_range_dps_;
            got_gyro_ = true;
            // 串口一次读取可能含零帧或多帧。只在收到完整、校验正确的 0x52 帧时计数。
            if (calib_count_ < calib_samples_) {
                gx_sum_ += wxRawRadS();
                gy_sum_ += wyRawRadS();
                gz_sum_ += wzRawRadS();
                ++calib_count_;
            }
            break;
        case 0x53:  // 角度 °
            raw_.roll_deg  = s16(&d[0]) / 32768.0 * angle_range_deg_;
            raw_.pitch_deg = s16(&d[2]) / 32768.0 * angle_range_deg_;
            raw_.yaw_deg   = s16(&d[4]) / 32768.0 * angle_range_deg_;
            got_angle_ = true;
            break;
        default:
            break;  // 忽略其他帧（磁场/四元数/时间等）
    }
}

// 折到 (-π, π]，与训练端 atan2 的取值域严格一致
static double wrapPi(double a) {
    const double PI = 3.14159265358979323846, TWO = 2.0 * PI;
    a = std::fmod(a, TWO);          // 先压到 (-2π, 2π)
    if (a <= -PI)      a += TWO;
    else if (a > PI)   a -= TWO;
    return a;
}

// ---- 零偏校准 ----
void Wt901::beginCalib(int samples) {
    // 重标定时不能沿用上轮的半帧或就绪标记。
    st_ = WAIT_HEAD;
    idx_ = 0;
    got_angle_ = got_gyro_ = got_acc_ = false;
    calib_samples_ = samples;
    calib_count_ = 0;
    gx_sum_ = gy_sum_ = gz_sum_ = 0;
    calib_on_ = false;
}

bool Wt901::calibDone() const {
    return ready() && calib_samples_ > 0 && calib_count_ >= calib_samples_;
}

void Wt901::applyCalib() {
    if (!calibDone()) return;
    gx_bias_ = gx_sum_ / calib_count_;
    gy_bias_ = gy_sum_ / calib_count_;
    gz_bias_ = gz_sum_ / calib_count_;
    // 初始姿态基准 = 校准完成时的当前角度
    r0_ = raw_.roll_deg  * DEG2RAD;
    p0_ = raw_.pitch_deg * DEG2RAD;
    y0_ = raw_.yaw_deg   * DEG2RAD * yaw_sign_;
    calib_on_ = true;
}

// ---- 校正后物理量 ----
double Wt901::rollRad()  const { return (raw_.roll_deg  * DEG2RAD) - r0_; }
double Wt901::pitchRad() const { return (raw_.pitch_deg * DEG2RAD) - p0_; }
// yaw：先取符号约定、再减开机零点、最后折到 (-π,π]
//   为什么必须折：IMU 自己输出的是 ±180°（已折过一次），而 y0_ 是开机那一瞬的值。
//   若开机时 IMU 指向 170°，则只要再转 10° 原始值就翻到 -180°，raw - y0 = -350°，
//   直接超出训练端 atan2 的 (-π,π] 取值域（网络没见过 |yaw|>π 的样本）。
double Wt901::yawRad()   const { return wrapPi(raw_.yaw_deg * DEG2RAD * yaw_sign_ - y0_); }

double Wt901::wxRadS() const { return calib_on_ ? wxRawRadS() - gx_bias_ : wxRawRadS(); }
double Wt901::wyRadS() const { return calib_on_ ? wyRawRadS() - gy_bias_ : wyRawRadS(); }
double Wt901::wzRadS() const { return calib_on_ ? wzRawRadS() - gz_bias_ : wzRawRadS(); }
