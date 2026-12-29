# deploy/test/ — 硬件通信测试程序

四个独立测试程序，分别验证香橙派与 IMU、Arduino/舵机、触地 GPIO、ELRS 接收机（CRSF）的通信。
**先单独测通每个硬件，再跑主程序。**

## 编译

在香橙派上（项目根目录）：

```bash
cd deploy
cmake -B build_test -DCMAKE_BUILD_TYPE=Release
cmake --build build_test -j
```

产物在 `build_test/test_*/`。

## 测试顺序

### 1. test_imu — WT901 IMU

```bash
cd build_test/test_imu
sudo ./test_imu /dev/ttyUSB0 115200
```

**预期现象：**
- 每 100ms 打印一行 roll/pitch/yaw、角速度、加速度
- 静止平放：roll≈0, pitch≈0, yaw 不动；角速度≈0；az≈1.0g
- 手动转 IMU：数值跟随变化，无跳变

**不通时排查：**
- `ls /dev/ttyUSB*` 看设备在不在
- `dmesg | tail` 看 USB 转串口有没有识别
- 波特率对不对（WT901 默认 115200）
- 权限：`sudo usermod -aG dialout $USER` 后重登

### 2. test_actuator — Arduino + 12 路舵机

**⚠️ 先把机器人架空！舵机会动！**

```bash
cd build_test/test_actuator
sudo ./test_actuator /dev/ttyACM0 115200
```

**流程：**
1. 全部舵机回中 1500μs（50mm）
2. 等回车开始
3. 依次单独扫每一路 leg_01 ~ leg_12：1500→1000→1500→2000→1500
4. 全部回中结束

**预期现象：**
- 每路舵机单独伸缩，能看出对应哪条腿
- 方向正确：1000μs=全缩，2000μs=全伸
- 如果某路不动：查 Arduino 接线、舵机电源

**不通时排查：**
- `ls /dev/ttyACM*` 看 Arduino 在不在
- Arduino IDE 里串口监视器能收到数据吗（115200）
- 舵机电源够不够（12 路舵机不能只靠 USB 供电）

### 3. test_gpio — 12 路触地 GPIO

```bash
cd build_test/test_gpio
sudo ./test_gpio /dev/gpiochip0 41,139,96,357,356,140,141,36,97,99,38,98
```

**预期现象：**
- 每 200ms 打印 12 路电平
- 用手按压力传感器（或短接 DO 到 GND/3.3V），对应 bit 翻转

**不通时排查：**
- `gpioinfo` 看 chip 和 line 号对不对
- `sudo apt install libgpiod-dev`
- 引脚有没有被 SPI/I2C/UART 占用
- 电平：传感器 DO 是 3.3V 还是 5V（5V 必须电平转换）

### 4. test_crsf — ELRS 接收机（CRSF 通道）

先不上硬件跑自检（验解码 / CRC / 重同步 / 预旋转互逆）：
```bash
cd build_test/test_crsf
./test_crsf --selftest
```
预期 6 项全 PASS。

实机（Zero 3W 用板载 UART7 = `/dev/ttyS7`，接线见下）：
```bash
sudo ./test_crsf /dev/ttyS7 420000
```
上位机/Windows 调试时换成 USB 转 TTL 的 `COMx` 或 `ttyUSB0`。
**预期现象：**
- 每 100ms 一屏 16 路通道（原始 11 bit 值 + 百分比），右上角有帧率与错帧计数
- 推右手杆（Mode2：副翼/升降，两轴都有回中弹簧），应该只有两路跟着动：CH2=纵轴、CH1=横轴
  （实测小鹰左手油：上=CH2 1811、下=CH2 174、右=CH1 1811、左=CH1 201）
- 注意 **CH16 会一直跳**（1795~1811 附近），那是 ELRS 的链路质量 LQ，不是杆量，别拿它当轴
- 拨一下开关通道，看哪一路跳 ±100% —— 那个就是急停通道

把这两个轴号与急停号填回 `config/config.yaml` 的 `rc_ch_y / rc_ch_x / rc_ch_kill`。

**不通时排查：**
- 波特率必须是 420000（CRSF 固定）；Linux 走 termios2/BOTHER，标准 termios 里没有这个速率
- `ls /dev/ttyS*`：UART 默认关闭，要 `sudo orangepi-config` → System → Hardware 勾 uart7 后重启，才出现 `/dev/ttyS7`
- `ttyS0` 是调试串口（3pin DEBUG 头）、`ttyS1` 是板载蓝牙，接接收机会失败或互相干扰
- 走 USB 转 TTL 时 `ls /dev/serial/by-id/` 固定设备名，避免 ttyUSB0/1 顺序乱掉
- 接线：只接 **RX 的 TX -> UART 的 RX**，RX 的 5V/GND -> 香橙派 5V/GND；RX 输出是 3.3V TTL，别把 5V 引到 3.3V 脚
- 接收机协议设 **CRSF**，不要设 *Inverted CRSF*（那要额外加反相器）
- 遥控器与接收机对频了吗（ELRS 对频后 RX 才有通道帧）
- err 一直涨而 frames 恒 0：先怀疑线序/波特率/协议，其次才是解析

## 四个都测通后

跑主程序：
```bash
cd build
./robot12_deploy ../config/config.yaml
```
