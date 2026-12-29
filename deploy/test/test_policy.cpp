// 无硬件验证：默认跑部署配置与方向映射。--forward 供 verify_numerics.py 批量比对。
#include "config.h"
#include "mlp.h"
#include "rc_input.h"
#include "state.h"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace {
void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

Mlp loadModel(const std::string& path) {
    Mlp net;
    net.init(38, 256, 12);
    require(net.load(path), "Cannot load 38-D model: " + path);
    return net;
}

void forwardRows(Mlp& net) {
    std::cout << std::setprecision(9);
    std::string line;
    bool any = false;
    while (std::getline(std::cin, line)) {
        std::istringstream input(line);
        float obs[38], actions[12];
        for (float& x : obs)
            require((input >> x) && std::isfinite(x), "Expected 38 finite input values per line");
        require((input >> std::ws).eof(), "Unexpected extra input");
        net.forward(obs, actions);
        for (int i = 0; i < 12; ++i) {
            require(std::isfinite(actions[i]), "Non-finite output");
            std::cout << (i ? " " : "") << actions[i];
        }
        std::cout << '\n';
        any = true;
    }
    require(any && std::cin.eof(), "Expected at least one observation");
}

void checkMotionWindow() {
    MotionWindow motion;
    StateBuilder builder;
    RobotState s;
    float obs[38];
    // 50 Hz 采集，1 Hz 决策。最后的差分起点在 860 和 880 ms 两次采样之间。
    const double pi = std::acos(-1.0);
    for (int ms = 0; ms <= 1000; ms += 20) {
        s.roll = -0.2 * ms / 1000;
        s.pitch = 0.1 * ms / 1000;
        s.yaw = std::remainder(pi + 0.4 * (ms - 870) / 1000, 2 * pi);
        motion.update(ms, s);
        if (ms < 125) require(s.motion_change[2] == 0, "Insufficient history");
    }
    builder.build(s, obs);
    require(std::abs(obs[33] + 0.025) < 1e-6 && std::abs(obs[34] - 0.0125) < 1e-6 &&
            std::abs(obs[35] - 0.05) < 1e-6, "125 ms interpolation across yaw wrap");
    s.yaw = 0;
    motion.update(2000, s);
    require(s.motion_change[2] == 0, "Stale samples must be discarded");
    s.yaw = 0.3;
    motion.update(2125, s);
    require(std::abs(s.motion_change[2] - 0.3) < 1e-6, "Exact interval");
}

void smokeTest(const std::string& configPath) {
    checkMotionWindow();
    Config cfg;
    cfg.load(configPath);
    require(cfg.getInt("obs_dim") == 38 && cfg.getInt("action_dim") == 12 &&
            cfg.getInt("hidden_size") == 256, "Unexpected network shape");
    auto net = loadModel(cfg.getPath("weights_path"));
    StateBuilder builder;
    builder.init(cfg.getDouble("leg_length_mid"), cfg.getDouble("leg_length_span"));
    RobotState s;
    for (auto& v : s.last_cmd_m) v = cfg.getDouble("init_leg_length_m");
    s.az_g = 1;
    s.contact = 7;
    const double low = cfg.getDouble("action_low"), high = cfg.getDouble("action_high");
    for (double yaw : {0.0, 1.57, 3.1, -3.1}) {
        s.yaw = yaw;
        for (int deg = 0; deg < 360; deg += 10) {
            const double a = deg * std::acos(-1.0) / 180.0;
            bodyDirToWorldCmd(std::cos(a), std::sin(a), yaw, s.cmd_cos, s.cmd_sin);
            float obs[38], actions[12];
            builder.build(s, obs);
            require(std::abs(obs[36] - std::cos(a)) < 1e-6 &&
                    std::abs(obs[37] - std::sin(a)) < 1e-6, "Body direction mismatch");
            net.forward(obs, actions);
            for (float x : actions)
                require(std::isfinite(x) && x >= low - 1e-6 && x <= high + 1e-6,
                        "Invalid leg command");
        }
    }
    std::cout << "PASS: 144 observations, 1728 actions\n";
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "--forward") {
            auto net = loadModel(argv[2]);
            forwardRows(net);
        } else {
            require(argc == 2, "Usage: test_policy CONFIG.yaml | --forward MODEL.bin");
            smokeTest(argv[1]);
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
