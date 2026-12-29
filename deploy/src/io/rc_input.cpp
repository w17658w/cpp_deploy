// rc_input.cpp — 杆位 -> 方向指令的映射实现
#include "rc_input.h"

#include <cmath>

static double clamp1(double v) {
    if (v < -1.0) return -1.0;
    if (v >  1.0) return  1.0;
    return v;
}

// 11 bit 通道值 -> -1..1（以中心/半程标定，两端余量由 clamp 吸收）
static double chanNorm(uint16_t raw, double center, double half) {
    if (half <= 1e-6) return 0.0;
    return (double)((double)raw - center) / half;
}

void RcMapper::init(const RcParams& p) {
    p_ = p;
    last_bx_ = 0.0;
    last_by_ = 1.0;
    has_last_ = false;
}

void RcMapper::update(const CrsfChannels& ch, uint64_t now_ms, RcStick& out) {
    out = RcStick();

    out.fresh = ch.valid && now_ms >= ch.last_ms &&
                (now_ms - ch.last_ms) <= (uint64_t)(p_.timeout_ms < 0 ? 0 : p_.timeout_ms);
    out.age_ms = (ch.valid && now_ms >= ch.last_ms) ? (double)(now_ms - ch.last_ms) : -1.0;

    const int ix = p_.ch_x - 1;
    const int iy = p_.ch_y - 1;
    if (!ch.valid || ix < 0 || iy < 0 || ix >= CRSF_MAX_CHANNELS || iy >= CRSF_MAX_CHANNELS) {
        out.bx = last_bx_;
        out.by = last_by_;
        return;
    }

    out.raw_x = (int)ch.raw[ix];
    out.raw_y = (int)ch.raw[iy];
    double x = clamp1(chanNorm(ch.raw[ix], p_.center, p_.half_range)) * (p_.inv_x ? -1.0 : 1.0);
    double y = clamp1(chanNorm(ch.raw[iy], p_.center, p_.half_range)) * (p_.inv_y ? -1.0 : 1.0);

    // 逐轴死区：先各自清零再合成。油门杆非回中（静态残余约 +8%），
    // 若只按合成幅度判死区，另一轴回中过程中的过渡采样会把锁存角带偏十几度
    // （实测左杆回中后曾锁在 161° 而不是 180°）。
    if (std::fabs(x) < p_.deadzone) x = 0.0;
    if (std::fabs(y) < p_.deadzone) y = 0.0;
    out.x = x;
    out.y = y;

    const int ik = p_.ch_kill - 1;
    if (ik >= 0 && ik < CRSF_MAX_CHANNELS) {
        const double k = chanNorm(ch.raw[ik], p_.center, p_.half_range) * (p_.inv_kill ? -1.0 : 1.0);
        out.kill = (k > p_.kill_thresh);
    }

    const double mag = std::hypot(out.x, out.y);
    if (out.fresh && !out.kill) {
        if (mag > 0.0) {
            // 杆离开死区：更新锁存方向（单位化，幅度信息按契约丢弃）
            last_bx_ = out.x / mag;
            last_by_ = out.y / mag;
            has_last_ = true;
        } else if (!has_last_) {
            // 首次就在死区：默认朝 +y（与训练奖励的"前进"一致）
            last_bx_ = 0.0;
            last_by_ = 1.0;
            has_last_ = true;
        }
    }

    out.bx = last_bx_;
    out.by = last_by_;
}

void bodyDirToWorldCmd(double bx, double by, double yaw, double& cmd_cos, double& cmd_sin) {
    const double n = std::hypot(bx, by);
    const double ux = (n > 1e-9) ? (bx / n) : 0.0;
    const double uy = (n > 1e-9) ? (by / n) : 1.0;
    const double cy = std::cos(yaw), sy = std::sin(yaw);
    // 世界系 = R(+yaw) * 机体系；state.cpp 的 [cy sy; -sy cy] 正好把它转回去
    cmd_cos = ux * cy - uy * sy;
    cmd_sin = ux * sy + uy * cy;
}
