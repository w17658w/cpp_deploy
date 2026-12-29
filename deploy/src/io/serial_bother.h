// serial_bother.h — Linux 非标波特率打开串口（termios2 + BOTHER）
//
// 标准 termios 的 Bxxx 常量里没有 420000，而 CRSF 固定就是 420000 8N1。
// 这里单独用 ioctl(TCSETS2) 把 c_ispeed/c_ospeed 直接写成任意整数。
// 只在 Linux 下编译（Windows 的 DCB 直接支持填任意 BaudRate）。
#pragma once

#include <string>

// 成功返回 fd（已配置 8N1 / 无流控 / 非阻塞读）；失败返回 -1，errno 保留
int serialOpenCustomBaud(const std::string& port, int baud);
