// crsf.cpp — CRSF 解码实现（逐字节状态机 + CRC8 校验）
#include "crsf.h"

#include <chrono>
#include <cstring>

static uint64_t nowMs() {
    return (uint64_t)std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

// 哪些首字节可以当帧起点。ELRS RX 发给飞控的是 0xC8，telemetry/设备帧可能是 0xEA/0xEC/0xEE。
// 误判由后面的长度合法性与 CRC8 兜底（1/256 量级）。
static bool isAddrByte(uint8_t b) {
    return b == 0xC8 || b == 0xEA || b == 0xEC || b == 0xEE;
}

// CRC-8/DVB-S2：poly=0xD5，init=0x00，MSB-first，无 xorout。
// 注意 poly 是 0xD5 而不是 0x07 —— 这是用真实 ELRS 接收机抓的 2466 帧反解出来的口径
// （0x07 会让所有真实帧全部校验失败；自检帧因为用同一个函数生成，反而看不出来）。
uint8_t crsfCrc8(const uint8_t* data, int len) {
    uint8_t crc = 0x00;
    for (int i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b)
            crc = (uint8_t)((crc & 0x80) ? ((crc << 1) ^ 0xD5) : (crc << 1));
    }
    return crc;
}

void CrsfParser::reset() {
    n_ = 0;
    total_ = 0;
    ch_ = CrsfChannels();
    link_ = CrsfLinkStats();
}

bool CrsfParser::feed(uint8_t b) {
    if (n_ == 0) {
        if (!isAddrByte(b)) return false;   // 还没对齐帧头，丢掉噪声字节
        buf_[n_++] = b;
        return false;
    }

    buf_[n_++] = b;

    if (n_ == 2) {
        // len 是"其后字节数"（type + payload + crc），至少 2（type + crc）
        const uint8_t len = buf_[1];
        if (len < 2 || len > 60) {
            ch_.errors++;
            n_ = 0;
            return false;
        }
        total_ = (int)len + 2;   // addr + len + len
    }

    if (total_ > 0 && n_ >= total_) {
        const bool ok = handleFrame(buf_, total_);
        n_ = 0;
        total_ = 0;
        return ok;
    }

    if (n_ >= BUF_MAX) {          // 兜底：长度字段异常时不要越界
        ch_.errors++;
        n_ = 0;
        total_ = 0;
    }
    return false;
}

bool CrsfParser::handleFrame(const uint8_t* f, int total) {
    const uint8_t len = f[1];
    const uint8_t type = f[2];
    const int payload_len = (int)len - 2;
    if (payload_len < 0 || total != (int)len + 2) {
        ch_.errors++;
        return false;
    }

    // CRC 覆盖 type..payload，共 len-1 字节
    if (crsfCrc8(&f[2], (int)len - 1) != f[total - 1]) {
        ch_.errors++;
        return false;
    }

    const uint8_t* p = &f[3];

    // ---- 0x16：16 通道 × 11 bit，LSB first 连续打包 ----
    if (type == CRSF_TYPE_RC_CHANNELS && payload_len >= 22) {
        uint32_t acc = 0;
        int nbits = 0, byte_i = 0;
        for (int i = 0; i < CRSF_MAX_CHANNELS; ++i) {
            while (nbits < 11) {
                acc |= (uint32_t)p[byte_i++] << nbits;
                nbits += 8;
            }
            ch_.raw[i] = (uint16_t)(acc & 0x07FFu);
            acc >>= 11;
            nbits -= 11;
        }
        ch_.count = CRSF_MAX_CHANNELS;
        ch_.valid = true;
        ch_.last_ms = nowMs();
        ch_.frames++;
        return true;
    }

    // ---- 0x14：链路统计，字段布局各家不同，只做原样保留供测试工具打印 ----
    if (type == CRSF_TYPE_LINK_STATS) {
        link_.len = payload_len > (int)sizeof(link_.payload) ? (int)sizeof(link_.payload) : payload_len;
        for (int i = 0; i < link_.len; ++i) link_.payload[i] = p[i];
        link_.valid = true;
        link_.last_ms = nowMs();
        return true;
    }

    return false;   // 其它帧类型（设备信息、参数读写…）忽略
}
