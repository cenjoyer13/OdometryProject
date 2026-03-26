#include "YoloDetector.h"
#include <iostream>

using namespace cv;
using namespace cv::dnn;

YoloDetector::YoloDetector(std::string modelPath) {
    try {
        // Load the neural network from the provided ONNX file
        net = readNetFromONNX(modelPath);

        // Configure the network to run on the CPU using OpenCV's backend.
        // (Can be changed to DNN_BACKEND_CUDA and DNN_TARGET_CUDA for GPU acceleration)
        net.setPreferableBackend(DNN_BACKEND_OPENCV);
        net.setPreferableTarget(DNN_TARGET_CPU);

        std::cout << "[YOLO] Model loaded successfully!" << std::endl;
    }
    catch (cv::Exception& e) {
        std::cerr << "[YOLO ERROR] " << e.what() << std::endl;
    }
}

std::vector<DetectionResult> YoloDetector::detect(Mat& image) {
    std::vector<DetectionResult> results;

    // Safety check: ensure the input image is valid
    if (image.empty()) return results;

    // --- 1. Pre-processing ---
    // Convert the image into a 4D blob for the neural network.
    // - Scales pixel values from [0, 255] to [0.0, 1.0] (1.0 / 255.0)
    // - Resizes the image to the standard YOLO input size (640x640)
    // - Swaps Red and Blue channels (OpenCV uses BGR, YOLO expects RGB)
    Mat blob;
    blobFromImage(image, blob, 1.0 / 255.0, Size(640, 640), Scalar(), true, false);
    net.setInput(blob);

    // --- 2. Inference ---
    // Run the forward pass to get the raw predictions from the network
    std::vector<Mat> outputs;
    try {
        net.forward(outputs, net.getUnconnectedOutLayersNames());
    }
    catch (cv::Exception&) { return results; }

    // --- 3. Post-processing ---
    // Extract the output tensor. Modern YOLO models typically output a 3D tensor
    // of shape [1, dimensions, rows] (e.g., [1, 84, 8400]).
    Mat& out_tensor = outputs[0];
    int dimensions = out_tensor.size[1]; // Features per anchor (4 bbox coords + class scores)
    int rows = out_tensor.size[2];       // Number of anchor boxes/predictions

    // Validate tensor dimensions to prevent memory access violations
    if (out_tensor.dims != 3 || rows > 100000) return results;

    // Reshape and transpose the tensor to make it easier to iterate over.
    // Transforms shape from [1, dimensions, rows] to [rows, dimensions].
    Mat output_2d = out_tensor.reshape(1, dimensions);
    Mat t_output;
    transpose(output_2d, t_output);

    float* data = (float*)t_output.data;

    std::vector<int> class_ids;
    std::vector<float> confidences;
    std::vector<Rect> boxes;

    // Iterate through all predictions
    for (int i = 0; i < rows; ++i) {
        float* row_ptr = data + (i * dimensions);
        float max_score = 0.0;
        int max_class_id = -1;

        // Find the class with the highest probability score for this prediction.
        // Class scores start at index 4 (0: cx, 1: cy, 2: w, 3: h)
        for (int j = 4; j < dimensions; ++j) {
            if (row_ptr[j] > max_score) {
                max_score = row_ptr[j];
                max_class_id = j - 4;
            }
        }

        // If the best class score exceeds our confidence threshold
        if (max_score >= 0.45) {
            // Extract bounding box center coordinates, width, and height (normalized to 640x640)
            float cx = row_ptr[0];
            float cy = row_ptr[1];
            float w = row_ptr[2];
            float h = row_ptr[3];

            // Calculate scaling factors to map the 640x640 output back to the original image resolution
            float scale_x = (float)image.cols / 640.0;
            float scale_y = (float)image.rows / 640.0;

            // Convert center (cx, cy) to top-left (left, top) and scale everything to the original image
            int left = int((cx - 0.5 * w) * scale_x);
            int top = int((cy - 0.5 * h) * scale_y);
            int width = int(w * scale_x);
            int height = int(h * scale_y);

            // Store the valid detection
            boxes.push_back(Rect(left, top, width, height));
            confidences.push_back(max_score);
            class_ids.push_back(max_class_id);
        }
    }

    // --- 4. Non-Maximum Suppression (NMS) ---
    // Filter out redundant, overlapping bounding boxes pointing to the same object.
    // Keeps the box with the highest confidence and removes boxes with an Intersection over Union (IoU) > 0.45.
    std::vector<int> indices;
    NMSBoxes(boxes, confidences, 0.45, 0.45, indices);

    // Collect the final, filtered results
    for (int idx : indices) {
        DetectionResult res;
        res.box = boxes[idx];
        res.confidence = confidences[idx];
        res.class_id = class_ids[idx];
        results.push_back(res);

        // Visually draw the accepted bounding box onto the original image frame (Green rectangle)
        rectangle(image, boxes[idx], Scalar(0, 255, 0), 2);
    }

    return results;
}