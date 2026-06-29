#include "onnxdetector.h"

#include <QColor>
#include <QFileInfo>
#include <QImage>
#include <QPainter>

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <vector>

OnnxDetector::OnnxDetector()
{
#ifdef USE_ONNXRUNTIME
    env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "ClothDetectionGUI");
    sessionOptions.SetIntraOpNumThreads(1);
    sessionOptions.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
#endif
}

OnnxDetector::~OnnxDetector() = default;

bool OnnxDetector::loadModel(const QString &modelPath, QString *errorMessage)
{
#ifndef USE_ONNXRUNTIME
    Q_UNUSED(modelPath);
    if (errorMessage) {
        *errorMessage = "当前工程未启用 ONNX Runtime C++ SDK。请在 CMake 中设置 ONNXRUNTIME_DIR 后重新编译。";
    }
    return false;
#else
    // C++ 推理只在编译时启用 ONNX Runtime 后可用；加载时顺便读取输入尺寸和输出节点名称。
    try {
        if (!QFileInfo::exists(modelPath)) {
            if (errorMessage) {
                *errorMessage = "ONNX 模型文件不存在: " + modelPath;
            }
            return false;
        }

#ifdef _WIN32
        const std::wstring widePath = modelPath.toStdWString();
        session = std::make_unique<Ort::Session>(*env, widePath.c_str(), sessionOptions);
#else
        const std::string utf8Path = modelPath.toStdString();
        session = std::make_unique<Ort::Session>(*env, utf8Path.c_str(), sessionOptions);
#endif

        Ort::AllocatorWithDefaultOptions allocator;

        auto inputNameAllocated = session->GetInputNameAllocated(0, allocator);
        inputName = inputNameAllocated.get();

        auto inputTypeInfo = session->GetInputTypeInfo(0);
        auto inputShape = inputTypeInfo.GetTensorTypeAndShapeInfo().GetShape();
        if (inputShape.size() == 4) {
            if (inputShape[2] > 0) {
                inputHeight = static_cast<int>(inputShape[2]);
            }
            if (inputShape[3] > 0) {
                inputWidth = static_cast<int>(inputShape[3]);
            }
        }
        if (inputWidth <= 0) inputWidth = 640;
        if (inputHeight <= 0) inputHeight = 640;

        outputNames.clear();
        outputNamePtrs.clear();
        const size_t outputCount = session->GetOutputCount();
        for (size_t i = 0; i < outputCount; ++i) {
            auto outputNameAllocated = session->GetOutputNameAllocated(i, allocator);
            outputNames.emplace_back(outputNameAllocated.get());
        }
        for (const std::string &name : outputNames) {
            outputNamePtrs.push_back(name.c_str());
        }

        return true;
    } catch (const Ort::Exception &e) {
        if (errorMessage) {
            *errorMessage = "ONNX Runtime 加载模型失败: " + QString::fromUtf8(e.what());
        }
        return false;
    } catch (const std::exception &e) {
        if (errorMessage) {
            *errorMessage = "加载模型异常: " + QString::fromUtf8(e.what());
        }
        return false;
    }
#endif
}

QList<DetectionResult> OnnxDetector::infer(const QString &imagePath,
                                           const QStringList &classNames,
                                           float confThreshold,
                                           QString *errorMessage)
{
#ifndef USE_ONNXRUNTIME
    Q_UNUSED(imagePath);
    Q_UNUSED(classNames);
    Q_UNUSED(confThreshold);
    if (errorMessage) {
        *errorMessage = "当前工程未启用 ONNX Runtime C++ SDK，无法执行 C++ ONNX 推理。";
    }
    return {};
#else
    // 一次完整推理流程：图片预处理 -> ONNX Runtime 前向计算 -> YOLO 输出解析 -> NMS 去重。
    if (!session) {
        if (errorMessage) {
            *errorMessage = "模型尚未加载。";
        }
        return {};
    }

    try {
        LetterboxInfo letterbox;
        std::vector<float> inputTensorValues = preprocessImage(imagePath, &letterbox, errorMessage);
        if (inputTensorValues.empty()) {
            return {};
        }

        std::array<int64_t, 4> inputShape = {1, 3, inputHeight, inputWidth};
        Ort::MemoryInfo memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value inputTensor = Ort::Value::CreateTensor<float>(memoryInfo,
                                                                inputTensorValues.data(),
                                                                inputTensorValues.size(),
                                                                inputShape.data(),
                                                                inputShape.size());

        const char *inputNames[] = {inputName.c_str()};
        Ort::RunOptions runOptions;
        std::vector<Ort::Value> outputTensors = session->Run(runOptions,
                                                             inputNames,
                                                             &inputTensor,
                                                             1,
                                                             outputNamePtrs.data(),
                                                             outputNamePtrs.size());
        if (outputTensors.empty()) {
            if (errorMessage) {
                *errorMessage = "ONNX Runtime 没有返回输出张量。";
            }
            return {};
        }

        QList<DetectionResult> detections = parseYoloOutput(outputTensors[0],
                                                            letterbox,
                                                            classNames,
                                                            confThreshold,
                                                            errorMessage);
        return nms(detections, nmsThreshold);
    } catch (const Ort::Exception &e) {
        if (errorMessage) {
            *errorMessage = "ONNX Runtime 推理失败: " + QString::fromUtf8(e.what());
        }
        return {};
    } catch (const std::exception &e) {
        if (errorMessage) {
            *errorMessage = "推理异常: " + QString::fromUtf8(e.what());
        }
        return {};
    }
#endif
}

#ifdef USE_ONNXRUNTIME
std::vector<float> OnnxDetector::preprocessImage(const QString &imagePath,
                                                 LetterboxInfo *info,
                                                 QString *errorMessage) const
{
    // 使用 YOLO 常见的 letterbox 预处理：等比例缩放并灰边填充，同时记录缩放和 padding 以便还原坐标。
    QImage image(imagePath);
    if (image.isNull()) {
        if (errorMessage) {
            *errorMessage = "图片读取失败: " + imagePath;
        }
        return {};
    }

    QImage rgb = image.convertToFormat(QImage::Format_RGB888);
    const int originalW = rgb.width();
    const int originalH = rgb.height();
    const float scale = std::min(inputWidth / static_cast<float>(originalW),
                                 inputHeight / static_cast<float>(originalH));
    const int resizedW = static_cast<int>(std::round(originalW * scale));
    const int resizedH = static_cast<int>(std::round(originalH * scale));
    const int padX = (inputWidth - resizedW) / 2;
    const int padY = (inputHeight - resizedH) / 2;

    QImage resized = rgb.scaled(resizedW, resizedH, Qt::IgnoreAspectRatio, Qt::SmoothTransformation);
    QImage canvas(inputWidth, inputHeight, QImage::Format_RGB888);
    canvas.fill(QColor(114, 114, 114));

    QPainter painter(&canvas);
    painter.drawImage(padX, padY, resized);
    painter.end();

    if (info) {
        info->scale = scale;
        info->padX = static_cast<float>(padX);
        info->padY = static_cast<float>(padY);
        info->originalWidth = originalW;
        info->originalHeight = originalH;
    }

    std::vector<float> tensor(3 * inputHeight * inputWidth);
    const int planeSize = inputHeight * inputWidth;
    for (int y = 0; y < inputHeight; ++y) {
        const uchar *line = canvas.constScanLine(y);
        for (int x = 0; x < inputWidth; ++x) {
            const int pixelOffset = x * 3;
            tensor[0 * planeSize + y * inputWidth + x] = line[pixelOffset + 0] / 255.0f;
            tensor[1 * planeSize + y * inputWidth + x] = line[pixelOffset + 1] / 255.0f;
            tensor[2 * planeSize + y * inputWidth + x] = line[pixelOffset + 2] / 255.0f;
        }
    }

    return tensor;
}

QList<DetectionResult> OnnxDetector::parseYoloOutput(const Ort::Value &outputTensor,
                                                     const LetterboxInfo &info,
                                                     const QStringList &classNames,
                                                     float confThreshold,
                                                     QString *errorMessage) const
{
    // 兼容 [1, C, N] 和 [1, N, C] 两类 YOLO 输出布局，并自动判断是否含 objectness 通道。
    QList<DetectionResult> detections;
    auto outputInfo = outputTensor.GetTensorTypeAndShapeInfo();
    std::vector<int64_t> shape = outputInfo.GetShape();
    if (shape.size() != 3) {
        if (errorMessage) {
            *errorMessage = "暂只支持 YOLO 检测输出 [1, C, N] 或 [1, N, C]。";
        }
        return detections;
    }

    const float *data = outputTensor.GetTensorData<float>();
    const int64_t dim1 = shape[1];
    const int64_t dim2 = shape[2];
    const bool channelFirst = dim1 < dim2;
    const int64_t attrs = channelFirst ? dim1 : dim2;
    const int64_t anchors = channelFirst ? dim2 : dim1;

    if (attrs < 5) {
        if (errorMessage) {
            *errorMessage = "YOLO 输出通道数异常。";
        }
        return detections;
    }

    const int knownClassCount = classNames.size();
    bool hasObjectness = false;
    int64_t numClasses = attrs - 4;
    if (knownClassCount > 0 && attrs == knownClassCount + 5) {
        hasObjectness = true;
        numClasses = knownClassCount;
    } else if (knownClassCount > 0 && attrs == knownClassCount + 4) {
        hasObjectness = false;
        numClasses = knownClassCount;
    } else if (attrs > 6) {
        // 默认按 YOLOv8: x,y,w,h + nc 解析。
        hasObjectness = false;
        numClasses = attrs - 4;
    }

    if (numClasses <= 0) {
        if (errorMessage) {
            *errorMessage = "无法从 YOLO 输出中解析类别分数。";
        }
        return detections;
    }

    auto at = [&](int64_t anchorIndex, int64_t attrIndex) -> float {
        if (channelFirst) {
            return data[attrIndex * anchors + anchorIndex];
        }
        return data[anchorIndex * attrs + attrIndex];
    };

    for (int64_t i = 0; i < anchors; ++i) {
        const float cx = at(i, 0);
        const float cy = at(i, 1);
        const float w = at(i, 2);
        const float h = at(i, 3);
        const float obj = hasObjectness ? at(i, 4) : 1.0f;
        const int64_t scoreOffset = hasObjectness ? 5 : 4;

        int bestClassId = -1;
        float bestScore = 0.0f;
        for (int64_t c = 0; c < numClasses; ++c) {
            const float score = obj * at(i, scoreOffset + c);
            if (score > bestScore) {
                bestScore = score;
                bestClassId = static_cast<int>(c);
            }
        }

        if (bestScore < confThreshold) {
            continue;
        }

        float x1 = cx - w / 2.0f;
        float y1 = cy - h / 2.0f;
        float x2 = cx + w / 2.0f;
        float y2 = cy + h / 2.0f;

        // 模型输出的是 letterbox 后的坐标，需要先去 padding 再除以缩放比例，还原到原图像素坐标。
        x1 = (x1 - info.padX) / info.scale;
        y1 = (y1 - info.padY) / info.scale;
        x2 = (x2 - info.padX) / info.scale;
        y2 = (y2 - info.padY) / info.scale;

        x1 = std::max(0.0f, std::min(x1, static_cast<float>(info.originalWidth - 1)));
        y1 = std::max(0.0f, std::min(y1, static_cast<float>(info.originalHeight - 1)));
        x2 = std::max(0.0f, std::min(x2, static_cast<float>(info.originalWidth - 1)));
        y2 = std::max(0.0f, std::min(y2, static_cast<float>(info.originalHeight - 1)));

        const float boxW = x2 - x1;
        const float boxH = y2 - y1;
        if (boxW <= 1.0f || boxH <= 1.0f) {
            continue;
        }

        DetectionResult det;
        det.classId = bestClassId;
        det.className = classNames.value(bestClassId, QString("class_%1").arg(bestClassId));
        det.confidence = bestScore;
        det.box = QRectF(x1, y1, boxW, boxH);
        detections.append(det);
    }

    return detections;
}
#endif

double OnnxDetector::iou(const QRectF &a, const QRectF &b)
{
    const double x1 = std::max(a.left(), b.left());
    const double y1 = std::max(a.top(), b.top());
    const double x2 = std::min(a.right(), b.right());
    const double y2 = std::min(a.bottom(), b.bottom());
    const double interW = std::max(0.0, x2 - x1);
    const double interH = std::max(0.0, y2 - y1);
    const double interArea = interW * interH;
    const double unionArea = a.width() * a.height() + b.width() * b.height() - interArea;
    return unionArea <= 0.0 ? 0.0 : interArea / unionArea;
}

QList<DetectionResult> OnnxDetector::nms(const QList<DetectionResult> &detections,
                                         float iouThreshold) const
{
    // 按置信度从高到低保留框，抑制与已保留框重叠过高的候选框，减少重复检测。
    QList<DetectionResult> sorted = detections;
    std::sort(sorted.begin(), sorted.end(), [](const DetectionResult &a, const DetectionResult &b) {
        return a.confidence > b.confidence;
    });

    QList<DetectionResult> kept;
    std::vector<bool> removed(sorted.size(), false);
    for (int i = 0; i < sorted.size(); ++i) {
        if (removed[i]) {
            continue;
        }
        kept.append(sorted[i]);
        for (int j = i + 1; j < sorted.size(); ++j) {
            if (removed[j]) {
                continue;
            }
            if (iou(sorted[i].box, sorted[j].box) > iouThreshold) {
                removed[j] = true;
            }
        }
    }
    return kept;
}
