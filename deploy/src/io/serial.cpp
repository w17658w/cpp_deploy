// serial.cpp — 串口封装实现（Windows Win32 / Linux termios 双平台）
#include "serial.h"

#include <stdexcept>
#include <cstring>

#ifdef _WIN32
// ==================== Windows (Win32 API) ====================
#include <windows.h>

Serial::Serial() : fd_(-1), handle_(nullptr) {}
Serial::~Serial() { close(); }

void Serial::open(const std::string& port, int baud) {
    close();
    HANDLE h = CreateFileA(port.c_str(),
                           GENERIC_READ | GENERIC_WRITE,
                           0, NULL, OPEN_EXISTING, 0, NULL);
    if (h == INVALID_HANDLE_VALUE)
        throw std::runtime_error("打开串口失败: " + port + " (错误码 " + std::to_string(GetLastError()) + ")");

    DCB dcb;
    memset(&dcb, 0, sizeof(dcb));
    dcb.DCBlength = sizeof(dcb);
    if (!GetCommState(h, &dcb)) { CloseHandle(h); throw std::runtime_error("GetCommState 失败: " + port); }
    dcb.BaudRate = baud;
    dcb.ByteSize = 8;
    dcb.Parity   = NOPARITY;
    dcb.StopBits = ONESTOPBIT;
    dcb.fBinary  = TRUE;
    if (!SetCommState(h, &dcb)) { CloseHandle(h); throw std::runtime_error("SetCommState 失败: " + port + " (波特率 " + std::to_string(baud) + "，部分 USB 转串口驱动不接受非标速率)"); }

    COMMTIMEOUTS to;
    memset(&to, 0, sizeof(to));
    to.ReadIntervalTimeout         = MAXDWORD;  // 非阻塞：立即返回当前已有字节
    to.ReadTotalTimeoutMultiplier  = 0;
    to.ReadTotalTimeoutConstant    = 0;
    SetCommTimeouts(h, &to);

    handle_ = h;
    fd_ = 0;  // 仅作"已打开"标记
}

void Serial::close() {
    if (handle_) { CloseHandle((HANDLE)handle_); handle_ = nullptr; }
    fd_ = -1;
}

int Serial::read(uint8_t* buf, int maxlen) {
    if (!handle_) return -1;
    DWORD got = 0;
    if (!ReadFile((HANDLE)handle_, buf, (DWORD)maxlen, &got, NULL)) return -1;
    return (int)got;
}

int Serial::write(const uint8_t* buf, int len) {
    if (!handle_) return -1;
    DWORD sent = 0;
    if (!WriteFile((HANDLE)handle_, buf, (DWORD)len, &sent, NULL)) return -1;
    return (int)sent;
}

#else
// ==================== Linux (termios) ====================
#include <fcntl.h>
#include <unistd.h>
#include <termios.h>

#include "serial_bother.h"   // 非标波特率（CRSF 420000）走 termios2 + BOTHER

Serial::Serial() : fd_(-1) {}
Serial::~Serial() { close(); }

// 标准波特率常量；返回 false 表示需要走 termios2/BOTHER 的非标路径
static bool baud_to_speed(int baud, speed_t* out) {
    switch (baud) {
        case 4800:   *out = B4800;   return true;
        case 9600:   *out = B9600;   return true;
        case 19200:  *out = B19200;  return true;
        case 38400:  *out = B38400;  return true;
        case 57600:  *out = B57600;  return true;
        case 115200: *out = B115200; return true;
        case 230400: *out = B230400; return true;
        default:     return false;
    }
}

void Serial::open(const std::string& port, int baud) {
    close();

    // 非标波特率（如 CRSF 420000）：termios 的 Bxxx 里没有，必须用 TCSETS2 直接写速率
    speed_t probe = B115200;
    if (!baud_to_speed(baud, &probe)) {
        int fd_custom = serialOpenCustomBaud(port, baud);
        if (fd_custom < 0) {
            const int e = errno;
            throw std::runtime_error("打开串口失败(非标波特率 " + std::to_string(baud) + "): " +
                                     port + " (" + strerror(e) + ")");
        }
        fd_ = fd_custom;
        return;
    }

    int fd = ::open(port.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (fd < 0)
        throw std::runtime_error("打开串口失败: " + port + " (" + strerror(errno) + ")");

    struct termios tio;
    memset(&tio, 0, sizeof(tio));
    if (tcgetattr(fd, &tio) != 0) { ::close(fd); throw std::runtime_error("tcgetattr 失败: " + port); }

    speed_t sp = probe;
    cfsetispeed(&tio, sp);
    cfsetospeed(&tio, sp);

    // 8N1，无流控，非阻塞读
    tio.c_cflag &= ~PARENB;   // 无校验
    tio.c_cflag &= ~CSTOPB;   // 1 停止位
    tio.c_cflag &= ~CSIZE;
    tio.c_cflag |=  CS8;      // 8 数据位
    tio.c_cflag &= ~CRTSCTS;  // 无硬件流控
    tio.c_cflag |=  CREAD | CLOCAL;

    tio.c_iflag &= ~(IXON | IXOFF | IXANY);  // 无软件流控
    tio.c_iflag &= ~(INLCR | ICRNL | IGNCR); // 不做换行转换（透传二进制）
    tio.c_iflag &= ~(ISTRIP | INPCK);        // 不剥第 8 位、不查奇偶
    tio.c_oflag &= ~OPOST;                    // 原始输出
    // 必须清 IEXTEN：否则 0x16(VLNEXT/Ctrl-V) 会被行规程当转义符吃掉，二进制帧会缺字节
    tio.c_lflag &= ~(ICANON | ECHO | ECHOE | ECHONL | ISIG | IEXTEN);  // 原始模式

    tio.c_cc[VMIN]  = 0;   // 非阻塞：read 立即返回
    tio.c_cc[VTIME] = 0;

    if (tcsetattr(fd, TCSANOW, &tio) != 0) { ::close(fd); throw std::runtime_error("tcsetattr 失败: " + port); }

    tcflush(fd, TCIOFLUSH);
    fd_ = fd;
}

void Serial::close() {
    if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
}

int Serial::read(uint8_t* buf, int maxlen) {
    if (fd_ < 0) return -1;
    int n = (int)::read(fd_, buf, maxlen);
    return n;  // 0=无数据, -1=错误
}

int Serial::write(const uint8_t* buf, int len) {
    if (fd_ < 0) return -1;
    return (int)::write(fd_, buf, len);
}

#endif
