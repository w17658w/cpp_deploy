// WT901 离线回放。只喂合成帧，不打开串口。
#include "wt901.h"

#include <cmath>
#include <cstdio>

namespace {
int failures = 0;
void check(bool ok, const char* name) {
    if (!ok) {
        std::fprintf(stderr, "[FAIL] %s\n", name);
        ++failures;
    }
}

void packet(Wt901& imu, uint8_t type, int16_t x, int16_t y, int16_t z, bool bad = false) {
    uint8_t frame[11] = {0x55, type};
    const int16_t values[] = {x, y, z};
    for (int i = 0; i < 3; ++i) {
        const uint16_t v = static_cast<uint16_t>(values[i]);
        frame[2 + 2 * i] = static_cast<uint8_t>(v);
        frame[3 + 2 * i] = static_cast<uint8_t>(v >> 8);
    }
    for (int i = 0; i < 10; ++i) frame[10] += frame[i];
    if (bad) frame[10] ^= 1;
    for (int i = 0; i < 10; ++i) check(imu.feed(frame[i]) == 0, "partial packet");
    check(imu.feed(frame[10]) == (bad ? 0 : type), "only valid frames report updates");
}
}  // namespace

int main() {
    Wt901 imu;
    imu.beginCalib(3);
    packet(imu, 0x51, 0, 0, 2048);
    packet(imu, 0x52, 10, -10, 20);
    packet(imu, 0x53, 0, 0, 0);
    check(imu.ready(), "one complete set of readings");
    for (int i = 0; i < 100; ++i) {
        if (imu.calibDone()) {
            check(false, "polling without new bytes must not advance calibration");
            break;
        }
    }
    packet(imu, 0x52, 90, 90, 90, true);
    packet(imu, 0x53, 0, 0, 0);
    check(!imu.calibDone(), "invalid checksum and non-gyro frames ignored");

    // 同一批串口数据里的两帧都应计入，超出目标数的第四帧不能改变均值。
    packet(imu, 0x52, 20, -20, 30);
    packet(imu, 0x52, 30, -30, 40);
    packet(imu, 0x52, 90, 90, 90);
    check(imu.calibDone(), "multiple gyro frames in one read");
    imu.applyCalib();
    packet(imu, 0x52, 20, -20, 30);
    check(std::fabs(imu.wxRadS()) < 1e-10 && std::fabs(imu.wyRadS()) < 1e-10 &&
          std::fabs(imu.wzRadS()) < 1e-10, "mean of first three valid gyro frames");

    // 以 +135° 为零点，传感器转到 -135°，实际只转过 +90°。
    for (int sign = -1; sign <= 1; sign += 2) {
        imu.setYawSign(sign);
        imu.beginCalib(1);
        packet(imu, 0x52, 0, 0, 0);
        packet(imu, 0x53, 0, 0, 24576);
        check(!imu.calibDone(), "recalibration needs a new accelerometer frame");
        packet(imu, 0x51, 0, 0, 2048);
        check(imu.calibDone(), "all sensors received");
        imu.applyCalib();
        packet(imu, 0x53, 0, 0, -24576);
        check(std::fabs(imu.yawRad() - sign * std::acos(-1.0) / 2) < 1e-10, "yaw wrap and sign");
    }
    if (!failures) std::puts("WT901 offline tests passed");
    return failures ? 1 : 0;
}
