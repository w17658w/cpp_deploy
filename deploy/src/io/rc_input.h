// rc_input.h — CRSF 通道 -> 机体系方向单位向量（死区锁存 / 失效保持 / 急停判定）
//
// 机体系：x = 右，y = 前；方向单位向量 b = (cosθ, sinθ)，θ=0 指 +x，θ=90° 指 +y
// （与策略的 [cos(θ−yaw), sin(θ−yaw)] 同一套约定，训练里"前进"就是 +y）。
//
// 杆映射：左右轴 -> b.x（右为正）；前后轴（油门轴）-> b.y（前为正）。
// 部署端存的是【世界系】cmd_cos/cmd_sin，所以这里用 IMU yaw 预旋转，
// state.cpp 再按 (θ−yaw) 转回机体系，两次旋转互抵，策略看到的正好是杆的方向。
#pragma once

#include <cstdint>

#include "crsf.h"

struct RcParams {
    int    ch_x = 1;             // 1-based 通道号：左右（Mode2 右手杆横轴/副翼，有回中）
    int    ch_y = 2;             // 1-based 通道号：前后（Mode2 右手杆纵轴/升降，有回中）
    bool   inv_x = false;
    bool   inv_y = false;
    int    ch_kill = 5;          // 急停通道（开关）；<=0 表示不用
    bool   inv_kill = false;
    double kill_thresh = 0.5;    // 归一化后超过该值视为急停
    double deadzone = 0.15;      // 逐轴死区：|x|、|y| 各自小于该值就清零（防杆回中/静态偏移时 θ 乱跳）
    double center = 992.0;       // CRSF 11 bit 中位
    double half_range = 819.0;   // 中位到 ±100% 的半程
    int    timeout_ms = 500;     // 超过该时间没收到 0x16 帧 -> 失效
};

struct RcStick {
    bool   fresh = false;        // timeout 内收到过合法通道帧
    bool   kill  = false;        // 急停通道触发
    double age_ms = -1.0;        // 距最近一帧的时间（-1 = 从未收到）
    int    raw_x = 0, raw_y = 0; // 原始 11 bit 值，便于校准
    double x = 0, y = 0;         // 归一化杆位（-1..1）
    double bx = 0, by = 1;       // 机体系方向单位向量（死区/失效时保持上次）
};

class RcMapper {
public:
    void init(const RcParams& p);
    // 用最新通道快照更新输出；内部维护死区锁存的方向
    void update(const CrsfChannels& ch, uint64_t now_ms, RcStick& out);

private:
    RcParams p_;
    double last_bx_ = 0.0, last_by_ = 1.0;
    bool   has_last_ = false;
};

// 机体系单位向量 -> 世界系指令（与 state.cpp 里的 yaw 旋转互为逆运算）
void bodyDirToWorldCmd(double bx, double by, double yaw, double& cmd_cos, double& cmd_sin);
