#ifndef ONNXDETECTOR_H
#define ONNXDETECTOR_H

#include <QList>
#include <QRectF>
#include <QString>
#include <QStringList>

#ifdef USE_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#include <memory>
#include <string>
#include <vector>
#endif

struct DetectionResult
{
    int classId = -1;
    QString className;
    float confidence = 0.0f;
    QRectF box;
};

class OnnxDetector
{
public:
    OnnxDetector();
    ~OnnxDetector();

    bool loadModel(const QString &modelPath, QString *errorMessage = nullptr);

    QList<DetectionResult> infer(const QString &imagePath,
                                  const QStringList &classNames,
                                  float confThreshold,
                                  QString *errorMessage = nullptr);

private:
    struct LetterboxInfo
    {
        float scale = 1.0f;
        float padX = 0.0f;
        float padY = 0.0f;
        int originalWidth = 0;
        int originalHeight = 0;
    };

#ifdef USE_ONNXRUNTIME
    std::vector<float> preprocessImage(const QString &imagePath,
                                       LetterboxInfo *info,
                                       QString *errorMessage) const;

    QList<DetectionResult> parseYoloOutput(const Ort::Value &outputTensor,
                                           const LetterboxInfo &info,
                                           const QStringList &classNames,
                                           float confThreshold,
                                           QString *errorMessage) const;
#endif

    QList<DetectionResult> nms(const QList<DetectionResult> &detections,
                               float iouThreshold) const;

    static double iou(const QRectF &a, const QRectF &b);

private:
#ifdef USE_ONNXRUNTIME
    std::unique_ptr<Ort::Env> env;
    std::unique_ptr<Ort::Session> session;
    Ort::SessionOptions sessionOptions;

    std::string inputName;
    std::vector<std::string> outputNames;
    std::vector<const char *> outputNamePtrs;
#endif

    int inputWidth = 640;
    int inputHeight = 640;
    float nmsThreshold = 0.45f;
};

#endif // ONNXDETECTOR_H
