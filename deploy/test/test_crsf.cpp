// test_crsf.cpp — ELRS 接收机 CRSF 串口测试
//
// 用法:
//   ./test_crsf --selftest           # 不上硬件：合成帧，验证解码/CRC/重同步
//   ./test_crsf [port] [baud]        # 默认 /dev/ttyUSB1 420000
//
// 实机现象：每 100ms 打印 16 路通道的原始值与百分比。推右手杆，应该正好有两个通道
//           跟着变化（Mode2 右手杆：1 号=横轴/副翼、2 号=纵轴/升降，两轴都有回中弹簧）；
//           记下这两个号，填进 config.yaml 的 rc_ch_x / rc_ch_y。开关通道拨一下，看哪个号跳 ±100%。
//           CH16 一直跳是 ELRS 链路质量 LQ，不是杆量。
//
// 退出: Ctrl+C
#include <atomic>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <signal.h>
#include <string>
#include <thread>

#include "crsf.h"
#include "rc_input.h"
#include "serial.h"

static std::atomic<bool> g_run{true};
static void onSig(int) { g_run = false; }

// 按 CRSF 规范合成一帧 0x16（16 通道，11 bit LSB first 打包）
// out 共 26 字节：addr / len=24 / type=0x16 / 22B payload / crc
static void buildRcFrame(const uint16_t ch[CRSF_MAX_CHANNELS], uint8_t out[26]) {
    std::memset(out, 0, 26);
    out[0] = 0xC8;   // 飞控地址
    out[1] = 24;     // payload(22) + type + crc
    out[2] = CRSF_TYPE_RC_CHANNELS;

    uint32_t acc = 0;
    int nbits = 0, byte_i = 3;
    for (int i = 0; i < CRSF_MAX_CHANNELS; ++i) {
        acc |= (uint32_t)(ch[i] & 0x07FFu) << nbits;
        nbits += 11;
        while (nbits >= 8) {
            out[byte_i++] = (uint8_t)(acc & 0xFFu);
            acc >>= 8;
            nbits -= 8;
        }
    }
    if (nbits > 0) out[byte_i++] = (uint8_t)(acc & 0xFFu);
    out[25] = crsfCrc8(&out[2], 23);   // type..payload
}

static int selftest() {
    int failed = 0;

    // ---- 1. 正常帧 ----
    uint16_t ch[CRSF_MAX_CHANNELS];
    for (int i = 0; i < CRSF_MAX_CHANNELS; ++i) ch[i] = (uint16_t)(172 + i * 100);
    uint8_t f[26];
    buildRcFrame(ch, f);

    CrsfParser p;
    for (int i = 0; i < 26; ++i) p.feed(f[i]);
    bool ok1 = p.channels().valid && p.channels().count == CRSF_MAX_CHANNELS;
    for (int i = 0; i < CRSF_MAX_CHANNELS && ok1; ++i)
        ok1 = ok1 && p.channels().raw[i] == ch[i];
    std::printf("[1] 正常 0x16 帧解码: %s（frames=%u errors=%u）\n",
                ok1 ? "PASS" : "FAIL", p.totalFrames(), p.totalErrors());
    if (!ok1) failed++;

    // ---- 2. CRC 改一位：必须被拒绝 ----
    CrsfParser p2;
    uint8_t bad[26];
    std::memcpy(bad, f, 26);
    bad[5] ^= 0x01;
    for (int i = 0; i < 26; ++i) p2.feed(bad[i]);
    bool ok2 = p2.totalFrames() == 0 && p2.totalErrors() >= 1;
    std::printf("[2] CRC 错帧被拒: %s（frames=%u errors=%u）\n",
                ok2 ? "PASS" : "FAIL", p2.totalFrames(), p2.totalErrors());
    if (!ok2) failed++;

    // ---- 3. 前置噪声字节后仍能锁到帧 ----
    CrsfParser p3;
    for (int i = 0; i < 10; ++i) p3.feed(0x5A);          // 噪声（不是任何合法地址）
    for (int r = 0; r < 2; ++r)                          // 两帧完整帧
        for (int i = 0; i < 26; ++i) p3.feed(f[i]);
    bool ok3 = p3.totalFrames() == 2;
    std::printf("[3] 噪声后锁帧: %s（frames=%u errors=%u）\n",
                ok3 ? "PASS" : "FAIL", p3.totalFrames(), p3.totalErrors());
    if (!ok3) failed++;

    // ---- 4. 半截帧之后能自己恢复（丢掉的至多一帧，不做静默错值）----
    CrsfParser p4a;
    for (int i = 0; i < 20; ++i) p4a.feed(f[i]);         // 半截帧
    for (int r = 0; r < 2; ++r)
        for (int i = 0; i < 26; ++i) p4a.feed(f[i]);
    bool ok4a = p4a.totalFrames() >= 1 && p4a.totalErrors() >= 1;
    std::printf("[4] 半截帧后恢复: %s（frames=%u errors=%u）\n",
                ok4a ? "PASS" : "FAIL", p4a.totalFrames(), p4a.totalErrors());
    if (!ok4a) failed++;

    // ---- 5. 边界值 0 / 2047 都要能还原（验证 11 bit 取位顺序）----
    uint16_t edge[CRSF_MAX_CHANNELS];
    for (int i = 0; i < CRSF_MAX_CHANNELS; ++i) edge[i] = (i % 2) ? 0 : 2047;
    buildRcFrame(edge, f);
    CrsfParser p5;
    for (int i = 0; i < 26; ++i) p5.feed(f[i]);
    bool ok5 = p5.channels().valid;
    for (int i = 0; i < CRSF_MAX_CHANNELS && ok5; ++i)
        ok5 = ok5 && p5.channels().raw[i] == edge[i];
    std::printf("[5] 边界值 0/2047 还原: %s\n", ok5 ? "PASS" : "FAIL");
    if (!ok5) failed++;

    // ---- 6. 杆方向预旋转 与 state.cpp 的 (θ−yaw) 旋转必须互逆 ----
    double worst = 0.0;
    for (int d = 0; d < 360; d += 10) {
        const double th  = d * 3.14159265358979 / 180.0;
        const double yaw = ((d * 7) % 360) * 3.14159265358979 / 180.0;
        const double bx = std::cos(th), by = std::sin(th);
        double cc = 0.0, cs = 0.0;
        bodyDirToWorldCmd(bx, by, yaw, cc, cs);
        const double cy = std::cos(yaw), sy = std::sin(yaw);
        const double rx = cc * cy + cs * sy;   // state.cpp 里的 obs[36]
        const double ry = cs * cy - cc * sy;   // state.cpp 里的 obs[37]
        worst = std::max(worst, std::hypot(rx - bx, ry - by));
    }
    const bool ok6 = worst < 1e-9;
    std::printf("[6] 预旋转/回旋互逆: %s（最大误差 %.2e）\n", ok6 ? "PASS" : "FAIL", worst);
    if (!ok6) failed++;

    std::printf("\n自检结果: %s（%d 项失败）\n", failed ? "FAIL" : "ALL PASS", failed);
    return failed ? 1 : 0;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--selftest") == 0)
        return selftest();

    std::string port = (argc > 1) ? argv[1] : "/dev/ttyUSB1";
    int baud = (argc > 2) ? std::atoi(argv[2]) : 420000;

    signal(SIGINT, onSig);
    signal(SIGTERM, onSig);

    std::printf("[test_crsf] 打开 %s @ %d（CRSF 固定 420000 8N1）...\n", port.c_str(), baud);
    Serial ser;
    try {
        ser.open(port, baud);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[err] %s\n", e.what());
        return 1;
    }
    std::printf("[ok] 串口已打开。推左手杆观察哪两路变化；拨开关找急停通道。Ctrl+C 退出\n");

    CrsfParser parser;
    uint8_t buf[512];
    auto last_print = std::chrono::steady_clock::now();
    uint32_t last_frames = 0, last_err = 0;

    while (g_run.load()) {
        int n = ser.read(buf, sizeof(buf));
        if (n > 0)
            for (int i = 0; i < n; ++i) parser.feed(buf[i]);

        auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_print).count() >= 100) {
            last_print = now;
            const CrsfChannels& c = parser.channels();
            if (!c.valid) {
                std::printf("等待通道帧（已收 %u 错帧）...\r", parser.totalErrors());
                continue;
            }

            const uint32_t df = c.frames - last_frames;
            const uint32_t de = c.errors - last_err;
            last_frames = c.frames;
            last_err = c.errors;

            std::printf("[frames %u  +%u/100ms  err %u  +%u]  原始 -> 百分比\n",
                        c.frames, df, c.errors, de);
            for (int row = 0; row < 4; ++row) {
                std::printf("  ");
                for (int col = 0; col < 4; ++col) {
                    const int i = row * 4 + col;
                    const double pct = ((double)c.raw[i] - 992.0) / 819.0 * 100.0;
                    std::printf("CH%-2d %4u %+6.0f%%   ", i + 1, c.raw[i], pct);
                }
                std::printf("\n");
            }
            if (parser.link().valid) {
                std::printf("  link stats(%d B): ", parser.link().len);
                for (int i = 0; i < parser.link().len; ++i)
                    std::printf("%02X ", parser.link().payload[i]);
                std::printf("\n");
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }

    ser.close();
    std::printf("\n[exit] 共 %u 帧，%u 错帧\n", parser.totalFrames(), parser.totalErrors());
    return 0;
}
