// state.h — 38 维状态组装（量纲/归一化严格对齐 env_genesis_vec.py 的 _get_state）
//
// 38 维分解（顺序与训练完全一致）:
//   [0..11]  命令腿长: norm = 2*(last_cmd_m - 0.05)/0.1   ∈ [-1,1]
//   [12..14] 姿态:     roll/pitch/yaw  原始 rad            （不归一化！）
//   [15..17] 角速度:   wx/wy/wz        原始 rad/s          （不归一化！）
//   [18..29] 触地:     0/1
//   [30..32] 比力:     ax/ay/az        g 单位（=线加速度-重力，加速度计原始读数）
//   [33..35] 最近 125 ms 的 Δroll/Δpitch/Δyaw（rad，折回 [-π,π)）
//   [36..37] 目标方向【相对机体系】: cos(θ_cmd − yaw), sin(θ_cmd − yaw)
//
// 注意：-R 无位置反馈，状态里没有"真实腿长"，只有"上一命令腿长"。
// [36..37] 的世界系 (cmd_cos, cmd_sin) 默认 90°（机体 +y）；运行时由遥控方向覆盖。
#pragma once

#include <array>
#include <cstdint>
#include <deque>

struct RobotState {
    double roll = 0, pitch = 0, yaw = 0;   // 姿态 rad，来自 WT901（校正后）
    double wx = 0, wy = 0, wz = 0;         // 角速度 rad/s，来自 WT901（校正后）
    double ax_g = 0, ay_g = 0, az_g = 0;   // 比力 g，来自 WT901 加速度计（原始读数）
    uint16_t contact = 0;                  // 12 bit 触地（GPIO 直读）
    double last_cmd_m[12] = {0};           // 上一帧动作 (m)
    double cmd_cos = 0.0, cmd_sin = 1.0;  // 世界系目标方向单位向量（默认 90°）
    std::array<double, 3> motion_change{};
};

// 只由采集线程更新。训练的姿态变化取一个环境步（30/240 s），动作则保持八步。
class MotionWindow {
public:
    void update(uint64_t time_ms, RobotState& state);

private:
    struct Sample { uint64_t time_ms; std::array<double, 3> angles; };
    std::deque<Sample> history_;
};

class StateBuilder {
public:
    void init(double leg_mid, double leg_span);

    // 从采集快照构造状态，不依赖决策调用频率。
    void build(const RobotState& s, float obs[38]) const;

private:
    double mid_ = 0.05, span_ = 0.1;
};
