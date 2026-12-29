// main.cpp — 双线程推理主程序（Zero 3W）
//
// 线程 A（采集）: 读 IMU（含加速度）+ 读触地 GPIO，刷新共享 latest_state
// 线程 B（主线程/决策）: 按 control_hz 快照 -> 组装 38 维 -> 前向 -> 12 动作 -> 下行帧(仅脉宽)
// 线程 C（遥控，可选）: 读 ELRS 接收机 CRSF 流 -> 通道快照（方向由主线程按最新 yaw 换算）
//
// 运行:  ./cpp_deploy [config.yaml]   （默认当前目录 config.yaml）
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <thread>
#include <mutex>
#include <vector>
#include <algorithm>

#include "config.h"
#include "serial.h"
#include "wt901.h"
#include "protocol.h"
#include "state.h"
#include "mlp.h"
#include "actuator.h"
#include "gpio.h"
#include "axis_calib.h"
#include "crsf.h"
#include "rc_input.h"

// ---------- 全局运行标志与共享状态 ----------
static std::atomic<bool> g_running{true};

struct SharedState {
    std::mutex mtx;
    RobotState st;
    bool imu_ok = false;
};

// ---------- 遥控（ELRS / CRSF）共享 ----------
struct RcShared {
    std::mutex mtx;
    CrsfChannels ch;      // 最近一次合法通道帧快照
    uint32_t frames = 0;
};

static uint64_t nowMs() {
    return (uint64_t)std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---------- 线程 C：读 CRSF（420k 约 42kB/s，必须独立线程 + 小周期轮询） ----------
static void rcLoop(Serial* rc, CrsfParser* parser, RcShared* sh, std::atomic<bool>* run) {
    uint8_t b[256];
    while (run->load()) {
        int n = rc->read(b, sizeof(b));
        if (n > 0) {
            for (int i = 0; i < n; ++i) parser->feed(b[i]);
            std::lock_guard<std::mutex> g(sh->mtx);
            sh->ch = parser->channels();
            sh->frames = parser->totalFrames();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
}

// ---------- 线程 A：采集 ----------
static void acquireLoop(Serial* imu, Wt901* wt, ContactGpio* gpio, MountCalib* mount,
                        SharedState* sh, double imu_hz, const double imu_pos[3],
                        std::atomic<bool>* run) {
    auto period = std::chrono::microseconds((long long)(1e6 / imu_hz));
    while (run->load()) {
        auto next = std::chrono::steady_clock::now() + period;

        uint8_t b[512];
        int n = imu->read(b, sizeof(b));
        if (n > 0) {
            for (int i = 0; i < n; ++i) wt->feed(b[i]);
            std::lock_guard<std::mutex> g(sh->mtx);
            // 安装补偿：姿态用「已减零偏基准的相对角」（对齐训练端 body_ori = SPAWN_QUAT_INV * world_quat）
            // 角速度/比力用去零偏后的传感器系量，再经 R_mount^T 转机体系
            mount->applyOrientation(wt->rollRad(), wt->pitchRad(), wt->yawRad(),
                                    sh->st.roll, sh->st.pitch, sh->st.yaw);
            double w[3] = {wt->wxRadS(), wt->wyRadS(), wt->wzRadS()};
            double f[3] = {wt->axG(), wt->ayG(), wt->azG()};
            double w_r[3], f_r[3];
            mount->applyVec(w, w_r);
            mount->applyVec(f, f_r);
            sh->st.wx    = w_r[0];
            sh->st.wy    = w_r[1];
            sh->st.wz    = w_r[2];

            // 比力杠杆臂修正：sf_cm = sf_imu - (α×r + ω×(ω×r))，抵消 IMU 不在质心的额外加速度
            static double prev_w[3] = {0, 0, 0};
            static bool has_prev_w = false;
            static auto prev_t = std::chrono::steady_clock::now();
            auto now = std::chrono::steady_clock::now();
            double dt = std::chrono::duration<double>(now - prev_t).count();
            prev_t = now;
            double alpha[3] = {0, 0, 0};
            if (has_prev_w && dt > 1e-6) {
                alpha[0] = (w_r[0] - prev_w[0]) / dt;
                alpha[1] = (w_r[1] - prev_w[1]) / dt;
                alpha[2] = (w_r[2] - prev_w[2]) / dt;
            }
            prev_w[0] = w_r[0]; prev_w[1] = w_r[1]; prev_w[2] = w_r[2];
            has_prev_w = true;
            double wxr[3] = { w_r[1] * imu_pos[2] - w_r[2] * imu_pos[1],
                              w_r[2] * imu_pos[0] - w_r[0] * imu_pos[2],
                              w_r[0] * imu_pos[1] - w_r[1] * imu_pos[0] };
            double wxwxr[3] = { w_r[1] * wxr[2] - w_r[2] * wxr[1],
                                w_r[2] * wxr[0] - w_r[0] * wxr[2],
                                w_r[0] * wxr[1] - w_r[1] * wxr[0] };
            double axr[3] = { alpha[1] * imu_pos[2] - alpha[2] * imu_pos[1],
                              alpha[2] * imu_pos[0] - alpha[0] * imu_pos[2],
                              alpha[0] * imu_pos[1] - alpha[1] * imu_pos[0] };
            const double G = 9.81;
            sh->st.ax_g  = f_r[0] - (axr[0] + wxwxr[0]) / G;
            sh->st.ay_g  = f_r[1] - (axr[1] + wxwxr[1]) / G;
            sh->st.az_g  = f_r[2] - (axr[2] + wxwxr[2]) / G;
            sh->imu_ok   = wt->ready();
        }

        // 触地直接读 GPIO（不再走 Arduino 上行）
        if (gpio && gpio->ok()) {
            std::lock_guard<std::mutex> g(sh->mtx);
            sh->st.contact = gpio->read();
        }

        std::this_thread::sleep_until(next);
    }
}

// ---------- 主程序 ----------
int main(int argc, char** argv) {
    std::string cfg_path = (argc > 1) ? argv[1] : "config/config.yaml";

    Config cfg;
    try {
        cfg.load(cfg_path);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[err] %s\n", e.what());
        return 1;
    }

    std::printf("[init] 打开 IMU 串口 %s @ %d\n",
                cfg.getString("imu_port").c_str(), cfg.getInt("imu_baud"));
    Serial imu, ard;
    try {
        imu.open(cfg.getString("imu_port"), cfg.getInt("imu_baud"));
        std::printf("[init] 打开 Arduino 串口 %s @ %d\n",
                    cfg.getString("arduino_port").c_str(), cfg.getInt("arduino_baud"));
        ard.open(cfg.getString("arduino_port"), cfg.getInt("arduino_baud"));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[err] %s\n", e.what());
        return 1;
    }

    // 网络
    int obs_dim = cfg.getInt("obs_dim"), hid = cfg.getInt("hidden_size"), act = cfg.getInt("action_dim");
    Mlp net;
    net.init(obs_dim, hid, act);
    if (!net.load(cfg.getString("weights_path"))) {
        std::fprintf(stderr, "[err] 权重加载失败: %s\n", cfg.getString("weights_path").c_str());
        return 1;
    }
    std::printf("[init] 权重加载成功（%d->%d->%d->%d）\n", obs_dim, hid, hid, act * 2);

    // 状态组装
    StateBuilder sb;
    sb.init(cfg.getDouble("leg_length_mid"), cfg.getDouble("leg_length_span"));

    // 舵机映射
    ActuatorMap act_map;
    act_map.init(cfg.getDouble("actuator_stroke_m"),
                 cfg.getDouble("pulse_min_us"), cfg.getDouble("pulse_max_us"));

    // 触地 GPIO（香橙派直读）
    std::vector<int> gpio_lines = cfg.getIntList("contact_gpio_lines");
    ContactGpio gpio;
    gpio.init(cfg.getString("contact_gpio_chip"), gpio_lines,
              cfg.getBool("contact_active_high"));
    std::printf("[init] 触地 GPIO %s（%zu 路）: %s\n",
                cfg.getString("contact_gpio_chip").c_str(), gpio_lines.size(),
                gpio.ok() ? "OK" : "不可用（检查引脚/权限/是否装 libgpiod）");

    // IMU 安装位置（用于比力的杠杆臂修正：sf_cm = sf_imu - (α×r + ω×(ω×r))）
    std::vector<double> imu_pos = cfg.getDoubleList("imu_mount_pos_m");
    if (imu_pos.size() < 3) imu_pos.resize(3, 0.0);
    std::printf("[init] IMU 安装位置 (%.4f, %.4f, %.4f) m\n",
                imu_pos[0], imu_pos[1], imu_pos[2]);

    // IMU（量程注入）
    Wt901 wt;
    wt.setAccelRange(cfg.getDouble("accel_range_g"));
    wt.setGyroRange(cfg.getDouble("gyro_range_dps"));
    wt.setAngleRange(cfg.getDouble("angle_range_deg"));
    if (cfg.has("imu_yaw_sign")) wt.setYawSign(cfg.getDouble("imu_yaw_sign"));

    // ---- 零偏校准：静止采 N 帧 ----
    std::printf("[calib] 请保持机器人静止，采集零偏...\n");
    wt.beginCalib(cfg.getInt("zero_bias_samples"));
    {
        uint8_t b[512];
        auto t0 = std::chrono::steady_clock::now();
        while (!wt.calibDone() && g_running.load()) {
            int n = imu.read(b, sizeof(b));
            for (int i = 0; i < n; ++i) wt.feed(b[i]);
            if (wt.ready()) wt.feedCalibSample();
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10)) {
                std::fprintf(stderr, "[warn] 校准超时（10s），用已采样本继续\n");
                break;
            }
        }
        wt.applyCalib();
        std::printf("[calib] 零偏校准完成（陀螺仪偏置 %.4f %.4f %.4f rad/s）\n",
                    wt.wxRawRadS() - wt.wxRadS(), wt.wyRawRadS() - wt.wyRadS(),
                    wt.wzRawRadS() - wt.wzRadS());
    }

    // ---- 安装角补偿：机器人摆到零姿态后，用「原始欧拉角」做安装基准 R_mount ----
    MountCalib mount;
    if (cfg.getBool("enable_axis_calib")) {
        // 用已减零偏基准的角度做安装基准（此时≈0，机器人摆到零姿态即对齐训练端出生姿态）
        mount.calibrate(wt.rollRad(), wt.pitchRad(), wt.yawRad());
        std::printf("[calib] 安装角补偿已启用（相对角 roll=%.1f° pitch=%.1f° yaw=%.1f°）\n",
                    wt.rollRad() * 57.2958, wt.pitchRad() * 57.2958, wt.yawRad() * 57.2958);
    } else {
        std::printf("[calib] 安装角补偿未启用\n");
    }

    // ---- 初始动作 / 上一命令 ----
    SharedState sh;
    double init_len = cfg.getDouble("init_leg_length_m");
    for (int i = 0; i < 12; ++i) sh.st.last_cmd_m[i] = init_len;

    // ---- 默认方向（遥控没接管时用；config 里 cmd_dir_default_deg，缺省 90° = 机体 +y）----
    {
        const double D2R = 3.14159265358979323846 / 180.0;
        double def_deg = cfg.has("cmd_dir_default_deg") ? cfg.getDouble("cmd_dir_default_deg") : 90.0;
        sh.st.cmd_cos = std::cos(def_deg * D2R);
        sh.st.cmd_sin = std::sin(def_deg * D2R);
        std::printf("[init] 默认方向 %.0f°（cmd_cos=%.2f cmd_sin=%.2f）\n",
                    def_deg, sh.st.cmd_cos, sh.st.cmd_sin);
        // 38 维 goal 版是等方向训练（cmd_dir 每局 uniform 采样、五项奖励全投影到 cmd_dir），
        // 所以任何方向都合法；90° 只是与"杆上 = 前进"的操作习惯对齐
        std::printf("[warn] 首次上电请架空验证方向（策略等方向训练，任意方向都可走）\n");
    }

    // ---- 遥控方向通道（ELRS 接收机 / CRSF）----
    RcParams rcp;
    rcp.ch_x = cfg.has("rc_ch_x") ? cfg.getInt("rc_ch_x") : rcp.ch_x;
    rcp.ch_y = cfg.has("rc_ch_y") ? cfg.getInt("rc_ch_y") : rcp.ch_y;
    rcp.inv_x = cfg.has("rc_inv_x") ? cfg.getBool("rc_inv_x") : rcp.inv_x;
    rcp.inv_y = cfg.has("rc_inv_y") ? cfg.getBool("rc_inv_y") : rcp.inv_y;
    rcp.ch_kill = cfg.has("rc_ch_kill") ? cfg.getInt("rc_ch_kill") : rcp.ch_kill;
    rcp.inv_kill = cfg.has("rc_inv_kill") ? cfg.getBool("rc_inv_kill") : rcp.inv_kill;
    rcp.kill_thresh = cfg.has("rc_kill_thresh") ? cfg.getDouble("rc_kill_thresh") : rcp.kill_thresh;
    rcp.deadzone = cfg.has("rc_deadzone") ? cfg.getDouble("rc_deadzone") : rcp.deadzone;
    rcp.center = cfg.has("rc_center") ? cfg.getDouble("rc_center") : rcp.center;
    rcp.half_range = cfg.has("rc_half_range") ? cfg.getDouble("rc_half_range") : rcp.half_range;
    rcp.timeout_ms = cfg.has("rc_timeout_ms") ? cfg.getInt("rc_timeout_ms") : rcp.timeout_ms;

    bool rc_enabled = false;
    bool rc_stop_on_loss = false;
    RcMapper rc_map;
    rc_map.init(rcp);
    Serial rc;
    CrsfParser rc_parser;
    RcShared rc_sh;

    if (cfg.has("rc_enable") && cfg.getBool("rc_enable")) {
        std::string rc_port = cfg.getString("rc_port");
        int rc_baud = cfg.getInt("rc_baud");
        std::printf("[init] 遥控串口 %s @ %d（CRSF：%d号=左右, %d号=前后, 急停 %d号/阈值 %.2f）\n",
                    rc_port.c_str(), rc_baud, rcp.ch_x, rcp.ch_y, rcp.ch_kill, rcp.kill_thresh);
        try {
            rc.open(rc_port, rc_baud);
            rc_enabled = true;
            std::printf("[init] 遥控串口已打开，等待通道帧...\n");
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[warn] 遥控串口打不开，退回默认方向: %s\n", e.what());
        }
        std::string fs = cfg.has("rc_fail_safe") ? cfg.getString("rc_fail_safe") : "hold";
        rc_stop_on_loss = (fs == "stop");
        if (!rc_stop_on_loss && fs != "hold")
            std::fprintf(stderr, "[warn] rc_fail_safe 只认 hold/stop，收到 \"%s\"，按 hold 处理\n", fs.c_str());
    } else {
        std::printf("[init] 遥控通道未启用（rc_enable: false），方向固定走上面的默认值\n");
    }

    const double kill_len = cfg.has("kill_hold_len_m") ? cfg.getDouble("kill_hold_len_m") : 0.03;

    double ctrl_hz = cfg.getDouble("control_hz");
    double imu_hz = cfg.getDouble("imu_read_hz");

    // ---- 启动采集线程 A ----
    std::thread t(acquireLoop, &imu, &wt, &gpio, &mount, &sh, imu_hz, imu_pos.data(), &g_running);

    // ---- 启动遥控线程 C（可选）----
    std::thread trc;
    if (rc_enabled)
        trc = std::thread(rcLoop, &rc, &rc_parser, &rc_sh, &g_running);


    std::printf("[run] 启动决策循环 @ %.1f Hz（Ctrl+C 退出）\n", ctrl_hz);
    auto ctrl_period = std::chrono::microseconds((long long)(1e6 / ctrl_hz));

    // ---- 决策循环（线程 B）----
    float obs[38];
    float action[12] = {0.0f};   // 冻结时也会被日志读，先清零
    uint16_t pulse[12];
    uint8_t down[DOWN_LEN];
    uint64_t tick = 0;

    while (g_running.load()) {
        auto next = std::chrono::steady_clock::now() + ctrl_period;

        // 快照最新状态
        RobotState snap;
        {
            std::lock_guard<std::mutex> g(sh.mtx);
            snap = sh.st;
        }

        // ---- 遥控方向：杆 -> 机体系单位向量 -> 世界系指令（用本拍 yaw 预旋转）----
        RcStick stick;
        bool freeze = false;
        uint32_t rc_frames = 0, rc_err = 0;
        if (rc_enabled) {
            {
                std::lock_guard<std::mutex> g(rc_sh.mtx);
                rc_map.update(rc_sh.ch, nowMs(), stick);
                rc_frames = rc_sh.frames;
                rc_err = rc_sh.ch.errors;
            }
            if (stick.kill) {
                freeze = true;                          // 急停通道优先
            } else if (!stick.fresh && rc_stop_on_loss) {
                freeze = true;                          // 链路失效 + rc_fail_safe=stop
            } else if (stick.age_ms < 0.0) {
                // 从未收到过通道帧（接收机没接/没对频）：保持开机的默认方向，不擅自猜"前进"
            } else {
                // fresh，或失效但 hold：都用锁存方向，按当前 yaw 重算世界系
                bodyDirToWorldCmd(stick.bx, stick.by, snap.yaw, snap.cmd_cos, snap.cmd_sin);
            }
        }

        if (!freeze) {
            // 组装 38 维 -> 前向 -> 12 动作
            sb.build(snap, obs);
            net.forward(obs, action);

            // 动作(m) -> 脉宽(μs) -> 下行帧 -> 写 Arduino
            for (int i = 0; i < 12; ++i) {
                double a = action[i];
                a = std::max(cfg.getDouble("action_low"), std::min(cfg.getDouble("action_high"), a));
                pulse[i] = act_map.lengthToPulse(a);
                snap.last_cmd_m[i] = a;   // 更新上一命令（供下帧状态）
            }
        } else {
            // 急停：不跑策略，12 路锁在 kill_hold_len_m（软停；硬停仍要断电/断舵机电源）
            for (int i = 0; i < 12; ++i) {
                pulse[i] = act_map.lengthToPulse(kill_len);
                snap.last_cmd_m[i] = kill_len;
            }
        }
        buildDownFrame(pulse, down);
        ard.write(down, DOWN_LEN);

        // 回写 last_cmd
        {
            std::lock_guard<std::mutex> g(sh.mtx);
            for (int i = 0; i < 12; ++i) sh.st.last_cmd_m[i] = snap.last_cmd_m[i];
        }

        if ((++tick) % 10 == 1) {
            const double PI = 3.14159265358979323846;
            double cmd_deg = std::atan2(snap.cmd_sin, snap.cmd_cos) * 180.0 / PI;
            std::printf("[run] tick=%llu  leg0=%.3fm  roll=%.2f pitch=%.2f yaw=%.2f  "
                        "cmd=%.0f°  acc=(%.2f,%.2f,%.2f)g  contact=0x%03x\n",
                        (unsigned long long)tick, action[0], snap.roll, snap.pitch, snap.yaw,
                        cmd_deg, snap.ax_g, snap.ay_g, snap.az_g, snap.contact);

            if (rc_enabled) {
                std::printf("[rc ] stick=(%+.2f,%+.2f) body_dir=(%+.2f,%+.2f) age=%.0fms "
                            "fresh=%d kill=%d freeze=%d frames=%u err=%u\n",
                            stick.x, stick.y, stick.bx, stick.by, stick.age_ms,
                            (int)stick.fresh, (int)stick.kill, (int)freeze, rc_frames, rc_err);
                if (!stick.fresh)
                    std::printf("[warn] CRSF %s——按 rc_fail_safe 处理\n",
                                stick.age_ms < 0 ? "从未收到通道帧" : "通道帧已超时");
            }
        }

        std::this_thread::sleep_until(next);
    }

    g_running.store(false);
    if (trc.joinable()) trc.join();
    if (t.joinable()) t.join();
    gpio.close();
    imu.close();
    ard.close();
    rc.close();
    std::printf("[exit] 正常退出\n");
    return 0;
}
