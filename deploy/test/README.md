# deploy/test/ — 硬件通信测试程序

先跑离线测试，再按需单独验证 IMU、Arduino/舵机、触地 GPIO 和 ELRS 接收机。

## 编译

从仓库根目录执行以下命令。需要支持 C++17 的编译器和 CMake。

```bash
cmake -S deploy -B build -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j
ctest --test-dir build -C Release --output-on-failure
```

CTest 只运行离线测试。它会检查 CRSF 合成帧、WT901 校准和 yaw 跨界，以及仓库内 38 维模型的方向输入和动作范围。使用较旧的 CTest 时可进入 `build/` 执行 `ctest -C Release --output-on-failure`。

使用单配置生成器时，测试程序在 `build/test/`。Visual Studio 等多配置生成器会多一层 `Release/` 子目录。

姿态增量使用最近 125 ms 的 IMU 角度变化。采集线程使用串口读到有效角度帧的时间，在跨越 ±π 时沿最短角距离插值。若一批包含多帧角度，取最后一帧。启动时和采样间隔超过 125 ms 后，窗口未满时增量为零。

任一 IMU 分量超过 `imu_timeout_ms` 未刷新，主循环会跳过新的策略动作，在数据恢复后继续。此时 Arduino 仍可能保持上个目标，硬件急停需独立验证。

## 对比训练与部署的动作输出

有对应的 PyTorch 权重时，在装有 PyTorch 和 NumPy 的环境里从仓库根目录执行。将 `actor.pth` 换成自己的策略文件。

```bash
python deploy/tools/export_weights.py actor.pth -o build/actor.bin
python deploy/tools/verify_numerics.py actor.pth build/actor.bin --cpp build/test/test_policy
```

脚本同时比较 PyTorch、NumPy 和编译后的 C++ 在 16 组观测上的输出。最大绝对误差须小于 `1e-5` 米。旧版 34/36 维权重仅支持去掉 `--cpp` 的 NumPy 校验。

## 硬件测试

下列命令均从仓库根目录执行。除 `--selftest` 外需要对应的设备和访问权限。

### 1. test_imu — WT901 IMU

```bash
./build/test/test_imu /dev/ttyUSB0 115200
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
./build/test/test_actuator /dev/ttyACM0 115200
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
./build/test/test_gpio /dev/gpiochip0 37,139,96,357,356,140,141,36,97,99,38,98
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
./build/test/test_crsf --selftest
```
预期 6 项全 PASS。

实机（Zero 3W 用板载 UART7 = `/dev/ttyS7`，接线见下）：
```bash
./build/test/test_crsf /dev/ttyS7 420000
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

主程序会驱动执行器。先确认设备、遥控状态和保护措施，再从仓库根目录启动。
```bash
./build/robot12_deploy config/config.yaml
```
