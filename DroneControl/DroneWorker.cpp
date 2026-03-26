#include "DroneWorker.h"
#include "YoloDetector.h"
#include "OdometryTracker.h" 
#include "vehicles/multirotor/api/MultirotorRpcLibClient.hpp"
#include <chrono>
#include <thread>
#include <fstream> 
#include <cmath>    

using namespace msr::airlib;

void runDroneLogic(SharedContext* ctx) {
    try {
        MultirotorRpcLibClient client;
        client.confirmConnection();
        client.enableApiControl(true);
        client.armDisarm(true);
        client.takeoffAsync()->waitOnLastTask();

        // Initialize modules
        YoloDetector detector("best.onnx");
        OdometryTracker odometry;

        std::ofstream log_file("flight_log.csv");
        // Add new columns for AirSim ground truth coordinates
        log_file << "Time_s,FPS,Yolo_Error,Yolo_Yaw_Cmd,Yolo_Conf,Global_X_VO,Global_Y_VO,Global_Z_VO,Pitch_VO,Roll_VO,Yaw_VO,Global_X_VIO,Global_Y_VIO,Global_Z_VIO,Pitch_VIO,Roll_VIO,Yaw_VIO,True_X,True_Y,True_Z\n";
        std::cout << "[WORKER] System started. Recording data to flight_log.csv..." << std::endl;

        auto start_time = std::chrono::steady_clock::now();
        auto last_cmd_time = std::chrono::steady_clock::now();

        float last_error = 0.0f;
        float Kp = 0.15f;
        float Kd = 0.1f;

        while (ctx->is_running) {
            auto loop_start = std::chrono::steady_clock::now();

            DroneInput local_input;
            {
                std::lock_guard<std::mutex> lock(ctx->data_mutex);
                local_input = ctx->input;
            }

            vector<ImageCaptureBase::ImageRequest> request = {
                ImageCaptureBase::ImageRequest("0", ImageCaptureBase::ImageType::Scene, false, false)
            };
            vector<ImageCaptureBase::ImageResponse> response = client.simGetImages(request);

            float log_error = 0.0f;
            float log_yaw_cmd = 0.0f;
            float log_confidence = 0.0f;
            int log_is_found = 0;

            float auto_yaw_rate = 0.0f;
            bool target_found = false;

            if (!response.empty() && response[0].image_data_uint8.size() > 0) {
                cv::Mat raw_frame_pointer(response[0].height, response[0].width, CV_8UC3,
                    (void*)response[0].image_data_uint8.data());
                cv::Mat frame = raw_frame_pointer.clone();

                if (!frame.empty()) {
                    // --- 1. RUN ODOMETRY IF ENABLED ---
                    // === NEW: Read gyroscope (IMU) data from AirSim ===
                    MultirotorState state = client.getMultirotorState();
                    auto q = state.kinematics_estimated.pose.orientation;

                    // === Quaternion math: Conversion to Euler angles (radians) ===

                    // 1. Roll (rotation around X-axis)
                    float sinr_cosp = 2.0f * (q.w() * q.x() + q.y() * q.z());
                    float cosr_cosp = 1.0f - 2.0f * (q.x() * q.x() + q.y() * q.y());
                    float roll = std::atan2(sinr_cosp, cosr_cosp);

                    // 2. Pitch (rotation around Y-axis)
                    float sinp = 2.0f * (q.w() * q.y() - q.z() * q.x());
                    float pitch;
                    if (std::abs(sinp) >= 1.0f)
                        pitch = std::copysign(CV_PI / 2.0f, sinp); // Clamp to 90 degrees if out of bounds [-1, 1]
                    else
                        pitch = std::asin(sinp);

                    // 3. Yaw (rotation around Z-axis)
                    float siny_cosp = 2.0f * (q.w() * q.z() + q.x() * q.y());
                    float cosy_cosp = 1.0f - 2.0f * (q.y() * q.y() + q.z() * q.z());
                    float yaw = std::atan2(siny_cosp, cosy_cosp);

                    // Pack all three angles into a 3D vector (OpenCV)
                    cv::Vec3f imu_rotation(pitch, roll, yaw);
                    odometry.imu_rotation = imu_rotation;

                    // Pass the frame to the algorithm
                    if (local_input.enable_odometry) {
                        odometry.processFrame(frame);
                    }

                    // --- 2. RUN YOLO IF ENABLED ---
                    if (local_input.enable_yolo) {
                        std::vector<DetectionResult> people = detector.detect(frame);
                        float image_center_x = frame.cols / 2.0f;
                        DetectionResult best_target;
                        float min_dist = 100000.0f;

                        for (const auto& person : people) {
                            float cx = person.box.x + person.box.width / 2.0f;
                            float dist = std::abs(cx - image_center_x);

                            // Green rectangle - detected target
                            cv::rectangle(frame, person.box, cv::Scalar(0, 255, 0), 2);

                            if (dist < min_dist) {
                                min_dist = dist;
                                best_target = person;
                                target_found = true;
                            }
                        }

                        if (target_found) {
                            // Red rectangle - best target
                            cv::rectangle(frame, best_target.box, cv::Scalar(0, 0, 255), 3);
                            float obj_cx = best_target.box.x + best_target.box.width / 2.0f;
                            float error = obj_cx - image_center_x;

                            log_error = error;
                            log_confidence = best_target.confidence;
                            log_is_found = 1;

                            // EXECUTE PHYSICAL MOVEMENT ONLY IF 'T' IS HELD
                            if (local_input.enable_tracking) {
                                float derivative = error - last_error;
                                auto_yaw_rate = (error * Kp) + (derivative * Kd);

                                if (std::abs(error) < 20.0f) auto_yaw_rate = 0.0f;
                                if (auto_yaw_rate > 50.0f) auto_yaw_rate = 50.0f;
                                if (auto_yaw_rate < -50.0f) auto_yaw_rate = -50.0f;

                                log_yaw_cmd = auto_yaw_rate;
                                last_error = error;

                                // Draw a yellow targeting line
                                cv::line(frame, cv::Point(image_center_x, frame.rows / 2),
                                    cv::Point(obj_cx, best_target.box.y + best_target.box.height / 2),
                                    cv::Scalar(0, 255, 255), 2);
                            }
                            else {
                                last_error = 0.0f;
                                auto_yaw_rate = 0.0f; // Reset if the tracking button is released
                            }
                        }
                        else {
                            last_error = 0.0f;
                            auto_yaw_rate = 0.0f;
                        }
                    }
                    else {
                        last_error = 0.0f;
                        auto_yaw_rate = 0.0f;
                    }

                    // Send frame to UI
                    {
                        std::lock_guard<std::mutex> lock(ctx->data_mutex);
                        ctx->last_frame = frame;
                        ctx->has_new_frame = true;
                    }
                }
            }

            // --- MOVEMENT COMMANDS ---
            float final_yaw = 0.0f;
            if (local_input.yaw != 0) {
                final_yaw = local_input.yaw; // Manual keyboard control
            }
            else if (local_input.enable_tracking && target_found) {
                final_yaw = auto_yaw_rate;   // Automatic tracking ('T' is held)
            }

            auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_cmd_time).count() > 50) {
                YawMode ym(true, final_yaw);
                client.moveByVelocityBodyFrameAsync(local_input.vx, local_input.vy, local_input.vz, 0.15f,
                    DrivetrainType::MaxDegreeOfFreedom, ym);
                last_cmd_time = now;
            }

            // Logging
            double loop_duration = std::chrono::duration_cast<std::chrono::microseconds>(now - loop_start).count();
            double fps = (loop_duration > 0) ? (1000000.0 / loop_duration) : 0.0;
            double time_s = std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time).count() / 1000.0;

            // Read mathematical model data
            float gx_vo = 0, gy_vo = 0, gz_vo = 0, pitch_vo = 0, roll_vo = 0, yaw_vo = 0;
            float gx_vio = 0, gy_vio = 0, gz_vio = 0, pitch_vio = 0, roll_vio = 0, yaw_vio = 0;

            if (local_input.enable_odometry && odometry.is_tracking_active) {
                // APPLY GLOBAL COORDINATES
                gx_vo = odometry.global_translation_vo[0];
                gy_vo = odometry.global_translation_vo[1];
                gz_vo = odometry.global_translation_vo[2];
                pitch_vo = odometry.rotation[0];
                roll_vo = odometry.rotation[1];
                yaw_vo = odometry.rotation[2];

                gx_vio = odometry.global_translation_vio[0];
                gy_vio = odometry.global_translation_vio[1];
                gz_vio = odometry.global_translation_vio[2];
                pitch_vio = odometry.imu_rotation[0];
                roll_vio = odometry.imu_rotation[1];
                yaw_vio = odometry.imu_rotation[2];
            }

            // === Get Ground Truth from AirSim (C++ API) ===
            msr::airlib::MultirotorState state = client.getMultirotorState();

            // AirSim NED (North-East-Down): x=Forward, y=Right, z=Down
            // Custom Log Format: X=Right/Left, Y=Forward/Backward, Z=Altitude
            float true_x = state.kinematics_estimated.pose.position.y();  // AirSim East -> Log X
            float true_y = state.kinematics_estimated.pose.position.x();  // AirSim North -> Log Y
            float true_z = -state.kinematics_estimated.pose.position.z(); // AirSim Down (negative) -> Log Altitude

            if (log_file.is_open()) {
                log_file << time_s << "," << fps << "," << log_error << ","
                    << log_yaw_cmd << "," << log_confidence << ","
                    << gx_vo << "," << gy_vo << "," << gz_vo << ","
                    << pitch_vo << "," << roll_vo << "," << yaw_vo << ","
                    << gx_vio << "," << gy_vio << "," << gz_vio << ","
                    << pitch_vio << "," << roll_vio << "," << yaw_vio << ","
                    << true_x << "," << true_y << "," << true_z << "\n";
            }
        }

        log_file.close();
        client.landAsync()->waitOnLastTask();
        client.armDisarm(false);
        client.enableApiControl(false);
        std::cout << "[WORKER] Log file saved. Exiting." << std::endl;
    }
    catch (std::exception& e) {
        std::cerr << "[WORKER ERROR] " << e.what() << std::endl;
    }
}