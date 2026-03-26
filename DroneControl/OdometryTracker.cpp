#include "OdometryTracker.h"
#include <random>

using namespace cv;
using namespace std;

OdometryTracker::OdometryTracker() {
    orb = ORB::create(500);
    is_first_frame = true;
    is_tracking_active = false;
    is_ema_initialized = false;

    // Start at coordinates (0,0,0) with zero rotation ===
    global_translation_vo = cv::Vec3f(0.0f, 0.0f, 0.0f);
    global_translation_vio = cv::Vec3f(0.0f, 0.0f, 0.0f);
    global_R = cv::Mat::eye(3, 3, CV_64F); // 3x3 Identity matrix
}

// ==============================================================================
// MAIN PIPELINE
// ==============================================================================
void OdometryTracker::processFrame(Mat& frame) {
    if (frame.empty()) return;

    Mat frame_gray;
    cvtColor(frame, frame_gray, COLOR_BGR2GRAY);

    vector<KeyPoint> kp_new;
    Mat desc_new;
    orb->detectAndCompute(frame_gray, Mat(), kp_new, desc_new);

    if (desc_new.empty()) return;

    if (is_first_frame) {
        frame_gray.copyTo(old_gray);
        desc_new.copyTo(desc_old);
        kp_old = kp_new;
        is_first_frame = false;
        return;
    }

    // 1. Find feature matches (with custom filtering)
    vector<DMatch> good_matches = matchFeatures(desc_new, kp_new);

    // 2. Check if the drone is actually moving (Hover Protection)
    double avg_movement = calculateAverageMovement(good_matches, kp_new);

    if (avg_movement >= 2.0) {
        drawTrackingLines(frame, good_matches, kp_new);
    }

    // 3. Math: Trajectory recovery (if enough points are available)
    if (good_matches.size() >= 8 && avg_movement >= 2.0) {
        Mat R, t;

        // Execute RANSAC. If a reliable model is found, process the data
        if (estimatePoseRANSAC(good_matches, kp_new, R, t)) {
            // R is the local rotation matrix returned by recoverPose
            global_R = global_R * R;

            // Apply EMA filter to the translation vector
            applyEMAFilter((float)t.at<double>(0), (float)t.at<double>(1), (float)t.at<double>(2));

            // Calculate camera tilt angles
            float pitch, roll, yaw;
            calculateEulerAngles(global_R, pitch, roll, yaw);
            rotation[0] = pitch;
            rotation[1] = roll;
            rotation[2] = yaw;

            // 1. Integrate current step into the global map ===
            updateGlobalTrajectory(t);

            // 2. VO (Pure Visual Odometry) - trajectory with accumulated error
            updatePureVOTrajectory(t);

            is_tracking_active = true;
        }
        else {
            is_tracking_active = false; // RANSAC rejected the frame due to excessive noise
        }
    }
    else {
        is_tracking_active = false; // Drone is hovering or insufficient feature points
    }

    // 4. Update memory for the next frame
    if (avg_movement >= 2.0) {
        frame_gray.copyTo(old_gray);
        kp_old = kp_new;
        desc_new.copyTo(desc_old);
    }
}


// ==============================================================================
// HELPER METHODS IMPLEMENTATION (Math Blocks)
// ==============================================================================

int OdometryTracker::computeHammingDistance(const uchar* a, const uchar* b, int length) {
    int distance = 0;
    for (int i = 0; i < length; i++) {
        uchar xor_val = a[i] ^ b[i];
        while (xor_val > 0) {
            distance++;
            xor_val &= (xor_val - 1);
        }
    }
    return distance;
}

vector<DMatch> OdometryTracker::matchFeatures(const Mat& desc_new, const vector<KeyPoint>& kp_new) {
    vector<DMatch> good_matches;
    const float ratio_thresh = 0.75f;

    for (int i = 0; i < desc_old.rows; i++) {
        const uchar* query_desc = desc_old.ptr<uchar>(i);
        int best_dist = 256;
        int second_best_dist = 256;
        int best_match_index = -1;

        for (int j = 0; j < desc_new.rows; j++) {
            const uchar* train_desc = desc_new.ptr<uchar>(j);
            int dist = computeHammingDistance(query_desc, train_desc, 32);

            if (dist < best_dist) {
                second_best_dist = best_dist;
                best_dist = dist;
                best_match_index = j;
            }
            else if (dist < second_best_dist) {
                second_best_dist = dist;
            }
        }

        if (best_match_index != -1 && best_dist < ratio_thresh * second_best_dist && best_dist < 50) {
            Point2f pt_old = kp_old[i].pt;
            Point2f pt_new = kp_new[best_match_index].pt;
            double pixel_movement = norm(pt_new - pt_old);

            if (pixel_movement < 80.0) { // Kinematic filter
                DMatch match;
                match.queryIdx = i;
                match.trainIdx = best_match_index;
                match.distance = (float)best_dist;
                good_matches.push_back(match);
            }
        }
    }
    return good_matches;
}

double OdometryTracker::calculateAverageMovement(const vector<DMatch>& matches, const vector<KeyPoint>& kp_new) {
    double total_movement = 0.0;
    for (size_t i = 0; i < matches.size(); i++) {
        Point2f pt_new = kp_new[matches[i].trainIdx].pt;
        Point2f pt_old = kp_old[matches[i].queryIdx].pt;
        total_movement += norm(pt_new - pt_old);
    }
    return matches.empty() ? 0 : total_movement / matches.size();
}

void OdometryTracker::drawTrackingLines(Mat& frame, const vector<DMatch>& matches, const vector<KeyPoint>& kp_new) {
    for (size_t i = 0; i < matches.size(); i++) {
        Point2f pt_new = kp_new[matches[i].trainIdx].pt;
        Point2f pt_old = kp_old[matches[i].queryIdx].pt;
        line(frame, pt_old, pt_new, Scalar(0, 255, 0), 2);
        circle(frame, pt_new, 3, Scalar(0, 0, 255), -1);
    }
}

bool OdometryTracker::estimatePoseRANSAC(const vector<DMatch>& matches, const vector<KeyPoint>& kp_new, Mat& out_R, Mat& out_t) {
    int N = matches.size();
    int max_iterations = 500;
    float threshold = 0.005f;
    int best_inlier_count = 0;
    Mat best_E;
    vector<int> best_inliers_indices;

    random_device rd;
    mt19937 gen(rd());
    uniform_int_distribution<> distrib(0, N - 1);

    for (int iter = 0; iter < max_iterations; iter++) {
        vector<int> sample_indices;
        while (sample_indices.size() < 8) {
            int idx = distrib(gen);
            if (find(sample_indices.begin(), sample_indices.end(), idx) == sample_indices.end()) {
                sample_indices.push_back(idx);
            }
        }

        Mat A_sample(8, 9, CV_32F);
        for (int i = 0; i < 8; i++) {
            int match_idx = sample_indices[i];
            Point2f pt1 = kp_old[matches[match_idx].queryIdx].pt;
            Point2f pt2 = kp_new[matches[match_idx].trainIdx].pt;

            float u1 = (pt1.x - cx) / f; float v1 = (pt1.y - cy) / f;
            float u2 = (pt2.x - cx) / f; float v2 = (pt2.y - cy) / f;

            A_sample.at<float>(i, 0) = u2 * u1; A_sample.at<float>(i, 1) = u2 * v1; A_sample.at<float>(i, 2) = u2;
            A_sample.at<float>(i, 3) = v2 * u1; A_sample.at<float>(i, 4) = v2 * v1; A_sample.at<float>(i, 5) = v2;
            A_sample.at<float>(i, 6) = u1;      A_sample.at<float>(i, 7) = v1;      A_sample.at<float>(i, 8) = 1.0f;
        }

        Mat E_vec_sample;
        SVD::solveZ(A_sample, E_vec_sample);
        Mat E_hypothesis = E_vec_sample.reshape(1, 3);

        SVD svd_E(E_hypothesis, SVD::MODIFY_A);
        float s = (svd_E.w.at<float>(0) + svd_E.w.at<float>(1)) / 2.0f;
        Mat W = (Mat_<float>(3, 3) << s, 0, 0, 0, s, 0, 0, 0, 0);
        Mat E_corrected = svd_E.u * W * svd_E.vt;

        int current_inliers = 0;
        vector<int> current_inliers_indices;

        for (int i = 0; i < N; i++) {
            Point2f pt1 = kp_old[matches[i].queryIdx].pt;
            Point2f pt2 = kp_new[matches[i].trainIdx].pt;

            float u1 = (pt1.x - cx) / f; float v1 = (pt1.y - cy) / f;
            float u2 = (pt2.x - cx) / f; float v2 = (pt2.y - cy) / f;

            float e11 = E_corrected.at<float>(0, 0), e12 = E_corrected.at<float>(0, 1), e13 = E_corrected.at<float>(0, 2);
            float e21 = E_corrected.at<float>(1, 0), e22 = E_corrected.at<float>(1, 1), e23 = E_corrected.at<float>(1, 2);
            float e31 = E_corrected.at<float>(2, 0), e32 = E_corrected.at<float>(2, 1), e33 = E_corrected.at<float>(2, 2);

            float error = std::abs(u2 * (u1 * e11 + v1 * e12 + e13) + v2 * (u1 * e21 + v1 * e22 + e23) + 1.0f * (u1 * e31 + v1 * e32 + e33));

            if (error < threshold) {
                current_inliers++;
                current_inliers_indices.push_back(i);
            }
        }

        if (current_inliers > best_inlier_count) {
            best_inlier_count = current_inliers;
            E_corrected.copyTo(best_E);
            best_inliers_indices = current_inliers_indices;
        }
    }

    if (best_inlier_count >= 8) {
        vector<Point2f> pts1_inliers, pts2_inliers;
        for (int idx : best_inliers_indices) {
            pts1_inliers.push_back(kp_old[matches[idx].queryIdx].pt);
            pts2_inliers.push_back(kp_new[matches[idx].trainIdx].pt);
        }

        Mat K = (Mat_<double>(3, 3) << f, 0, cx, 0, f, cy, 0, 0, 1);
        Mat E_64F;
        best_E.convertTo(E_64F, CV_64F);

        // Cheirality check: OpenCV recoverPose
        recoverPose(E_64F, pts1_inliers, pts2_inliers, K, out_R, out_t);
        return true;
    }

    return false;
}

void OdometryTracker::applyEMAFilter(float raw_tx, float raw_ty, float raw_tz) {
    if (!is_ema_initialized) {
        smoothed_translation[0] = raw_tx;
        smoothed_translation[1] = raw_ty;
        smoothed_translation[2] = raw_tz;
        is_ema_initialized = true;
    }
    else {
        float alpha = 0.2f; // 20% new value, 80% inertia
        smoothed_translation[0] = (1.0f - alpha) * smoothed_translation[0] + alpha * raw_tx;
        smoothed_translation[1] = (1.0f - alpha) * smoothed_translation[1] + alpha * raw_ty;
        smoothed_translation[2] = (1.0f - alpha) * smoothed_translation[2] + alpha * raw_tz;
    }

    translation[0] = smoothed_translation[0];
    translation[1] = smoothed_translation[1];
    translation[2] = smoothed_translation[2];
}

void OdometryTracker::calculateEulerAngles(const Mat& R, float& pitch, float& roll, float& yaw) {
    float sy = std::sqrt(R.at<double>(0, 0) * R.at<double>(0, 0) + R.at<double>(1, 0) * R.at<double>(1, 0));

    if (sy >= 1e-6) {
        pitch = std::asin(-R.at<double>(2, 0));
        roll = std::atan2(R.at<double>(2, 1), R.at<double>(2, 2));
        yaw = std::atan2(R.at<double>(1, 0), R.at<double>(0, 0));
    }
    else {
        pitch = std::asin(-R.at<double>(2, 0));
        roll = 0;
        yaw = std::atan2(-R.at<double>(0, 1), R.at<double>(1, 1));
    }
}

// === VISUAL-INERTIAL ODOMETRY (VIO Sensor Fusion) ===
void OdometryTracker::updateGlobalTrajectory(const Mat& t_local) {
    double scale = 0.4;
    float yaw = imu_rotation[2];

    // 1. Extract local "steps" from the camera
    float right_step = (float)t_local.at<double>(0) * scale; // Camera X
    float up_step = (float)(-t_local.at<double>(1)) * scale; // Camera -Y
    float forward_step = (float)t_local.at<double>(2) * scale; // Camera Z

    // 2. Project steps onto the global map using absolute IMU yaw!
    // Standard 2D Rotation Matrix
    float global_dx = right_step * cos(yaw) + forward_step * sin(yaw);
    float global_dy = forward_step * cos(yaw) - right_step * sin(yaw);

    // 3. Accumulate integrated coordinates
    global_translation_vio[0] += global_dx; // Excel X (Left/Right)
    global_translation_vio[1] += global_dy; // Excel Y (Forward/Backward)
    global_translation_vio[2] += up_step;   // Altitude Z
}

// === PURE VISUAL ODOMETRY (No IMU, camera only) ===
// Used exclusively for comparing algorithm performance
void OdometryTracker::updatePureVOTrajectory(const Mat& t_local) {
    double scale = 0.4;
    float yaw = rotation[2];

    // 1. Extract local "steps" from the camera 
    float right_step = (float)t_local.at<double>(0) * scale; // Camera X
    float up_step = (float)(-t_local.at<double>(1)) * scale; // Camera -Y
    float forward_step = (float)t_local.at<double>(2) * scale; // Camera Z

    // 2. Project steps onto the global map using visual yaw
    // Standard 2D Rotation Matrix
    float global_dx = right_step * cos(yaw) + forward_step * sin(yaw);
    float global_dy = forward_step * cos(yaw) - right_step * sin(yaw);

    // 5. Record coordinates for "pure" visual odometry
    global_translation_vo[0] += global_dx;
    global_translation_vo[1] += global_dy;
    global_translation_vo[2] += up_step;
}