// serial_bother.cpp — 任意波特率串口（Linux only）
//
// 注意 include 顺序：本文件只用 <asm/termbits.h>（struct termios2 + BOTHER），
// 不与 <termios.h> 混用，避免同名结构体/常量重复定义。
#ifndef _WIN32

#include "serial_bother.h"

#include <asm/ioctls.h>
#include <asm/termbits.h>

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>

int serialOpenCustomBaud(const std::string& port, int baud) {
    if (baud <= 0) {
        errno = EINVAL;
        return -1;
    }

    const int fd = ::open(port.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (fd < 0) return -1;

    struct termios2 tio;
    std::memset(&tio, 0, sizeof(tio));
    if (::ioctl(fd, TCGETS2, &tio) != 0) {
        const int e = errno;
        ::close(fd);
        errno = e;
        return -1;
    }

    // 8N1，无校验、无流控、非阻塞、原始模式
    // 注意 IEXTEN：不清它的话行规程仍会把 0x16(VLNEXT/Ctrl-V) 当"字面转义"吃掉，
    // 正好把 CRSF 帧的类型字节 0x16 吞掉，导致所有通道帧 CRC 失败。
    tio.c_cflag &= (tcflag_t)~(CBAUD | CSIZE | PARENB | CSTOPB | CRTSCTS);
    tio.c_cflag |= (tcflag_t)(BOTHER | CS8 | CREAD | CLOCAL);

    tio.c_iflag &= (tcflag_t)~(IXON | IXOFF | IXANY | INLCR | ICRNL | IGNCR | ISTRIP | INPCK);
    tio.c_oflag &= (tcflag_t)~OPOST;
    tio.c_lflag &= (tcflag_t)~(ICANON | ECHO | ECHOE | ECHONL | ISIG | IEXTEN);
    tio.c_cc[VMIN]  = 0;
    tio.c_cc[VTIME] = 0;

    tio.c_ispeed = (unsigned int)baud;
    tio.c_ospeed = (unsigned int)baud;

    if (::ioctl(fd, TCSETS2, &tio) != 0) {
        const int e = errno;
        ::close(fd);
        errno = e;
        return -1;
    }

    // 清掉上电/热插拔时残留的噪声字节
    ::ioctl(fd, TCFLSH, TCIOFLUSH);
    return fd;
}

#endif  // !_WIN32
