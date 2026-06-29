#ifndef DATABASE_H
#define DATABASE_H

#include <QObject>
#include <QSqlDatabase>
#include <QList>
#include <QString>

struct InferenceRunRecord
{
    int id = -1;
    QString modelPath;
    QString imagePath;
    QString startedAt;
    QString finishedAt;
    QString status;
    QString message;
    int detectionCount = 0;
};

struct DetectionRecord
{
    int id = -1;
    int classId = -1;
    QString className;
    double confidence = 0.0;
    double x = 0.0;
    double y = 0.0;
    double width = 0.0;
    double height = 0.0;
};

struct TrainingRunRecord
{
    int id = -1;
    QString dataYaml;
    int epochs = 0;
    int batchSize = 0;
    QString startedAt;
    QString finishedAt;
    QString status;
    QString modelPath;
    QString metricsPath;
    QString runDir;
    QString resultsImagePath;
    QString argsPath;
    QString message;
    double precision = -1.0;
    double recall = -1.0;
    double map50 = -1.0;
    double map5095 = -1.0;
};

class DatabaseManager : public QObject
{
    Q_OBJECT

public:
    explicit DatabaseManager(QObject *parent = nullptr);
    ~DatabaseManager();

    bool initialize(const QString &databasePath);
    QString lastError() const;

    int createTrainingRun(const QString &dataYaml,
                          int epochs,
                          int batchSize,
                          int imageSize,
                          const QString &device,
                          const QString &baseModel,
                          double learningRate,
                          const QString &optimizer);
    bool finishTrainingRun(int runId,
                           const QString &status,
                           const QString &modelPath,
                           const QString &metricsPath,
                           const QString &message,
                           double precision = -1.0,
                           double recall = -1.0,
                           double map50 = -1.0,
                           double map5095 = -1.0,
                           const QString &runDir = QString(),
                           const QString &resultsImagePath = QString(),
                           const QString &argsPath = QString());

    int createQuantizationRun(const QString &sourceModel,
                              const QString &outputModel,
                              const QString &dataYaml,
                              const QString &precision);
    bool finishQuantizationRun(int runId, const QString &status, const QString &message);

    int createInferenceRun(const QString &modelPath, const QString &imagePath);
    bool addDetection(int inferenceRunId,
                      int classId,
                      const QString &className,
                      double confidence,
                      double x,
                      double y,
                      double width,
                      double height);
    bool finishInferenceRun(int runId, const QString &status, const QString &message);
    QList<InferenceRunRecord> inferenceRuns(int limit = 200);
    QList<DetectionRecord> detectionsForRun(int inferenceRunId);

private:
    bool execSchema();
    bool ensureColumn(const QString &tableName, const QString &columnName, const QString &definition);
    QString nowIso() const;

    QSqlDatabase database;
    QString errorMessage;
};

#endif // DATABASE_H
