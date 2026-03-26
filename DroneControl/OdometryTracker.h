#pragma once
#include <opencv2/opencv.hpp>
#include <vector>

class OdometryTracker {
public:
    OdometryTracker();
    void processFrame(cv::Mat& frame);

    cv::Vec3f translation;       // Smoothed translation (X, Y, Z)
    cv::Vec3f rotation;          // Angles (Pitch, Roll, Yaw) in radians
    cv::Vec3f imu_rotation;      // IMU Angles (Pitch, Roll, Yaw) in radians

    // === NEW: Global coordinates for logging ===
    cv::Vec3f global_translation_vio;
    cv::Vec3f global_translation_vo;

    bool is_tracking_active; // True if current tracking data is reliable

private:
    // Previous frame memory
    cv::Ptr<cv::ORB> orb;
    cv::Mat old_gray;
    cv::Mat desc_old;
    std::vector<cv::KeyPoint> kp_old;
    bool is_first_frame;

    // EMA filter memory
    cv::Vec3f smoothed_translation;
    bool is_ema_initialized;

    // Camera constants (AirSim 640x480)
    const float f = 320.0f;
    const float cx = 320.0f;
    const float cy = 240.0f;

    // Global orientation memory ===
    cv::Mat global_R;

    // ==========================================================
    // Helper methods
    // ==========================================================

    // 1. Feature matching
    int computeHammingDistance(const uchar* a, const uchar* b, int length = 32);
    std::vector<cv::DMatch> matchFeatures(const cv::Mat& desc_new, const std::vector<cv::KeyPoint>& kp_new);

    // 2. Motion analysis and visualization
    double calculateAverageMovement(const std::vector<cv::DMatch>& matches, const std::vector<cv::KeyPoint>& kp_new);
    void drawTrackingLines(cv::Mat& frame, const std::vector<cv::DMatch>& matches, const std::vector<cv::KeyPoint>& kp_new);

    // 3. RANSAC math and 3D reconstruction
    bool estimatePoseRANSAC(const std::vector<cv::DMatch>& matches, const std::vector<cv::KeyPoint>& kp_new, cv::Mat& out_R, cv::Mat& out_t);

    // 4. Filtering and conversion
    void calculateEulerAngles(const cv::Mat& R, float& pitch, float& roll, float& yaw);
    void applyEMAFilter(float raw_tx, float raw_ty, float raw_tz);

    // Trajectory integration methods ===
    void updateGlobalTrajectory(const cv::Mat& t_local);

    void updatePureVOTrajectory(const cv::Mat& t_local);
};