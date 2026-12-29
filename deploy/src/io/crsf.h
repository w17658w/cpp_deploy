// crsf.h — ELRS 接收机 CRSF 串口解码（通道帧 0x16 / 链路统计 0x14）
//
// 收端视角（ELRS RX -> 香橙派）的线格式：
//   [addr][len][type][payload ...][crc8]
//     addr : 1 字节设备地址（0xC8 飞控 / 0xEA 遥控器 / 0xEC 接收机 / 0xEE 发射机）
//     len  : 其后字节数 = payload 长度 + 2（type + crc）
//     crc8 : DVB-S2，poly=0xD5，init=0x00，不反射，覆盖 type..payload
//           （poly 值经真实 ELRS 接收机 2466 帧反解确认，用 0x07 会全军覆没）
//   通道帧 0x16：16 通道 × 11 bit = 176 bit = 22 字节 payload
//
// 通道值 11 bit：约 172 = -100%，992 = 中位，1811 = +100%（半程 819）。
//   两端取值随固件略有差异，实机务必先用 test_crsf 打印原始值校准后再填 config。
//
// 失效保护不依赖本文件：链路是否还在由"0x16 帧多久没来"判断（见 rc_input.h 的 timeout_ms）。
#pragma once

#include <cstdint>

constexpr uint8_t CRSF_TYPE_RC_CHANNELS = 0x16;   // 16 通道打包帧
constexpr uint8_t CRSF_TYPE_LINK_STATS  = 0x14;   // 链路统计（字段布局各家不同，仅原样保留）
constexpr int     CRSF_MAX_CHANNELS     = 16;

struct CrsfChannels {
    uint16_t raw[CRSF_MAX_CHANNELS] = {0};   // 11 bit 原始值
    int      count  = 0;                     // 已解出的通道数
    bool     valid  = false;                 // 是否收到过合法 0x16 帧
    uint64_t last_ms = 0;                    // 最近一次合法 0x16 帧（steady_clock ms）
    uint32_t frames = 0;                     // 合法 0x16 帧计数
    uint32_t errors = 0;                     // CRC 错 / 长度错的帧计数
};

struct CrsfLinkStats {
    bool     valid = false;
    uint64_t last_ms = 0;
    uint8_t  payload[12] = {0};   // 原样保留，测试工具里按 hex 打印
    int      len = 0;
};

// DVB-S2 CRC8（CRSF 用），data 为 type..payload，len 为该段字节数
uint8_t crsfCrc8(const uint8_t* data, int len);

class CrsfParser {
public:
    // 喂 1 个字节；返回 true 表示这一字节正好结束了一帧合法帧
    bool feed(uint8_t b);
    void reset();

    const CrsfChannels&  channels() const { return ch_; }
    const CrsfLinkStats& link()     const { return link_; }
    uint32_t totalFrames() const { return ch_.frames; }
    uint32_t totalErrors() const { return ch_.errors; }

private:
    bool handleFrame(const uint8_t* f, int total);

    static constexpr int BUF_MAX = 64;
    uint8_t buf_[BUF_MAX] = {0};
    int  n_ = 0;        // 已收字节数
    int  total_ = 0;    // 本帧总长（收到长度字节后确定）

    CrsfChannels  ch_;
    CrsfLinkStats link_;
};
