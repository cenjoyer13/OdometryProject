#pragma once
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <vector>
#include <string>

/**
 * Structure to hold the result of a single object detection.
 */
struct DetectionResult {
    cv::Rect box;       // Bounding box of the detected object
    float confidence;   // Confidence score of the detection (0.0 to 1.0)
    int class_id;       // Index of the detected class (e.g., 0 for person)
};

/**
 * YOLO Object Detector using OpenCV's DNN module.
 * This class wraps an ONNX-exported YOLO model, handling the pre-processing,
 * inference, and post-processing (including Non-Maximum Suppression) required
 * to extract bounding boxes from raw camera frames.
 */
class YoloDetector {
public:
    cv::dnn::Net net; // The deep neural network object

    // Constructor that loads the YOLO model from an ONNX file
    YoloDetector(std::string modelPath);

    /**
     Processes an image and returns a list of detected objects.
     */
    std::vector<DetectionResult> detect(cv::Mat& image);
};