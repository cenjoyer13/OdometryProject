#pragma once
#include <mutex>
#include <atomic>
#include <opencv2/core.hpp>

struct DroneInput {
    float vx = 0, vy = 0, vz = 0, yaw = 0;
    bool enable_yolo = false;      // Toggled with 'Y'
    bool enable_tracking = false;  // Toggled with 'T' (rotates the drone)
    bool enable_odometry = false;  // Toggled with 'O'
};

struct SharedContext {
    std::mutex data_mutex;
    cv::Mat last_frame;
    bool has_new_frame = false;
    DroneInput input;
    std::atomic<bool> is_running{ true };
};

void runDroneLogic(SharedContext* ctx);