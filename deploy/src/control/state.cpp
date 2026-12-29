// state.cpp — 状态组装实现
#include "state.h"

#include <cmath>

void StateBuilder::init(double leg_mid, double leg_span) {
    mid_ = leg_mid;
    span_ = leg_span;
}

static double wrapPi(double a) {
    const double PI = 3.14159265358979323846;
    while (a >= PI) a -= 2.0 * PI;
    while (a < -PI) a += 2.0 * PI;
    return a;
}

void MotionWindow::update(uint64_t time_ms, RobotState& s) {
    constexpr uint64_t window_ms = 125;
    // 首帧、时间回退、过长的采样间隔都不能与旧样本做差。
    if (!history_.empty() && (time_ms < history_.back().time_ms ||
                            time_ms - history_.back().time_ms > window_ms))
        history_.clear();
    if (!history_.empty() && time_ms == history_.back().time_ms) history_.pop_back();
    history_.push_back({time_ms, {s.roll, s.pitch, s.yaw}});
    s.motion_change.fill(0);
    if (time_ms - history_.front().time_ms < window_ms) return;

    // 插值到 t-125 ms。跨 ±π 时沿最短角距离插值，避免接缝处跳变。
    const uint64_t target = time_ms - window_ms;
    while (history_.size() > 2 && history_[1].time_ms <= target) history_.pop_front();
    const auto& a = history_[0];
    const auto& b = history_[1];
    const double ratio = double(target - a.time_ms) / double(b.time_ms - a.time_ms);
    for (int i = 0; i < 3; ++i) {
        const double past = a.angles[i] + ratio * wrapPi(b.angles[i] - a.angles[i]);
        s.motion_change[i] = wrapPi(history_.back().angles[i] - past);
    }
}

void StateBuilder::build(const RobotState& s, float obs[38]) const {
    // [0..11] 命令腿长归一化（-R 无位置反馈，用上一命令）
    for (int i = 0; i < 12; ++i)
        obs[i] = (float)(2.0 * (s.last_cmd_m[i] - mid_) / span_);

    // [12..14] 姿态（原始 rad，不归一化）
    obs[12] = (float)s.roll;
    obs[13] = (float)s.pitch;
    obs[14] = (float)s.yaw;

    // [15..17] 角速度（原始 rad/s，不归一化）
    obs[15] = (float)s.wx;
    obs[16] = (float)s.wy;
    obs[17] = (float)s.wz;

    // [18..29] 触地 0/1
    for (int i = 0; i < 12; ++i)
        obs[18 + i] = (float)((s.contact >> i) & 1u);

    // [30..32] 比力（g 单位，原始读数；已等于 sf_body/9.8，不额外归一化）
    obs[30] = (float)s.ax_g;
    obs[31] = (float)s.ay_g;
    obs[32] = (float)s.az_g;

    // [33..35] 由采集线程按训练的时间窗口计算。
    for (int i = 0; i < 3; ++i) obs[33 + i] = (float)s.motion_change[i];

    // [36..37] 目标方向【相对机体系】：把世界系 (cosθ, sinθ) 用 yaw 旋转成机体系
    // 与 env_genesis_vec.py 的 _get_state() 一致：
    //   c_rel = cosθ*cos(yaw) + sinθ*sin(yaw)
    //   s_rel = sinθ*cos(yaw) - cosθ*sin(yaw)
    // 注：这两个数 hypot 恒为 1，不做归一化。
    {
        const double cy = std::cos(s.yaw), sy = std::sin(s.yaw);
        obs[36] = (float)(s.cmd_cos * cy + s.cmd_sin * sy);
        obs[37] = (float)(s.cmd_sin * cy - s.cmd_cos * sy);
    }
}
