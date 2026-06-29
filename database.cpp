#include "database.h"

#include <QDateTime>
#include <QPair>
#include <QSqlError>
#include <QSqlQuery>
#include <QStringList>
#include <QVariant>

DatabaseManager::DatabaseManager(QObject *parent)
    : QObject(parent)
{
}

DatabaseManager::~DatabaseManager()
{
    if (database.isValid()) {
        database.close();
    }
}

bool DatabaseManager::initialize(const QString &databasePath)
{
    // 全项目只维护一个命名连接，避免 Qt 默认连接被重复创建导致数据库句柄混乱。
    const QString connectionName = "cloth_detection_connection";
    if (QSqlDatabase::contains(connectionName)) {
        database = QSqlDatabase::database(connectionName);
    } else {
        database = QSqlDatabase::addDatabase("QSQLITE", connectionName);
    }

    database.setDatabaseName(databasePath);
    if (!database.open()) {
        errorMessage = database.lastError().text();
        return false;
    }

    return execSchema();
}

QString DatabaseManager::lastError() const
{
    return errorMessage;
}

bool DatabaseManager::execSchema()
{
    // 建表语句负责新安装场景；后面的 ensureColumn 负责旧数据库升级，保留用户已有历史记录。
    const QStringList statements = {
        "CREATE TABLE IF NOT EXISTS training_runs ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT,"
        "data_yaml TEXT NOT NULL,"
        "epochs INTEGER NOT NULL,"
        "batch_size INTEGER NOT NULL,"
        "image_size INTEGER,"
        "device TEXT,"
        "base_model TEXT,"
        "learning_rate REAL,"
        "optimizer TEXT,"
        "started_at TEXT NOT NULL,"
        "finished_at TEXT,"
        "status TEXT NOT NULL,"
        "model_path TEXT,"
        "metrics_path TEXT,"
        "run_dir TEXT,"
        "results_image_path TEXT,"
        "args_path TEXT,"
        "precision REAL,"
        "recall REAL,"
        "map50 REAL,"
        "map5095 REAL,"
        "message TEXT"
        ")",

        "CREATE TABLE IF NOT EXISTS quantization_runs ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT,"
        "source_model TEXT NOT NULL,"
        "output_model TEXT,"
        "data_yaml TEXT NOT NULL,"
        "precision TEXT NOT NULL,"
        "started_at TEXT NOT NULL,"
        "finished_at TEXT,"
        "status TEXT NOT NULL,"
        "message TEXT"
        ")",

        "CREATE TABLE IF NOT EXISTS inference_runs ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT,"
        "model_path TEXT NOT NULL,"
        "image_path TEXT NOT NULL,"
        "started_at TEXT NOT NULL,"
        "finished_at TEXT,"
        "status TEXT NOT NULL,"
        "message TEXT"
        ")",

        "CREATE TABLE IF NOT EXISTS detections ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT,"
        "inference_run_id INTEGER NOT NULL,"
        "class_id INTEGER NOT NULL,"
        "class_name TEXT NOT NULL,"
        "confidence REAL NOT NULL,"
        "x REAL NOT NULL,"
        "y REAL NOT NULL,"
        "width REAL NOT NULL,"
        "height REAL NOT NULL,"
        "FOREIGN KEY(inference_run_id) REFERENCES inference_runs(id)"
        ")"
    };

    for (const QString &statement : statements) {
        QSqlQuery query(database);
        if (!query.exec(statement)) {
            errorMessage = query.lastError().text();
            return false;
        }
    }

    const QList<QPair<QString, QString>> trainingColumns = {
        {"image_size", "INTEGER"},
        {"device", "TEXT"},
        {"base_model", "TEXT"},
        {"learning_rate", "REAL"},
        {"optimizer", "TEXT"},
        {"run_dir", "TEXT"},
        {"results_image_path", "TEXT"},
        {"args_path", "TEXT"},
        {"precision", "REAL"},
        {"recall", "REAL"},
        {"map50", "REAL"},
        {"map5095", "REAL"}
    };

    for (const auto &column : trainingColumns) {
        if (!ensureColumn("training_runs", column.first, column.second)) {
            return false;
        }
    }

    return true;
}

bool DatabaseManager::ensureColumn(const QString &tableName,
                                   const QString &columnName,
                                   const QString &definition)
{
    // SQLite 没有简单的 ADD COLUMN IF NOT EXISTS，这里先查 PRAGMA，再按需迁移字段。
    QSqlQuery infoQuery(database);
    if (!infoQuery.exec("PRAGMA table_info(" + tableName + ")")) {
        errorMessage = infoQuery.lastError().text();
        return false;
    }

    while (infoQuery.next()) {
        if (infoQuery.value(1).toString() == columnName) {
            return true;
        }
    }

    QSqlQuery alterQuery(database);
    if (!alterQuery.exec("ALTER TABLE " + tableName + " ADD COLUMN " + columnName + " " + definition)) {
        errorMessage = alterQuery.lastError().text();
        return false;
    }

    return true;
}

int DatabaseManager::createTrainingRun(const QString &dataYaml,
                                       int epochs,
                                       int batchSize,
                                       int imageSize,
                                       const QString &device,
                                       const QString &baseModel,
                                       double learningRate,
                                       const QString &optimizer)
{
    // 训练开始时先写入 running 记录，训练完成或失败后再由 finishTrainingRun 补齐产物和指标。
    QSqlQuery query(database);
    query.prepare("INSERT INTO training_runs "
                  "(data_yaml, epochs, batch_size, image_size, device, base_model, learning_rate, optimizer, started_at, status) "
                  "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)");
    query.addBindValue(dataYaml);
    query.addBindValue(epochs);
    query.addBindValue(batchSize);
    query.addBindValue(imageSize);
    query.addBindValue(device);
    query.addBindValue(baseModel);
    query.addBindValue(learningRate);
    query.addBindValue(optimizer);
    query.addBindValue(nowIso());
    query.addBindValue("running");

    if (!query.exec()) {
        errorMessage = query.lastError().text();
        return -1;
    }

    return query.lastInsertId().toInt();
}

bool DatabaseManager::finishTrainingRun(int runId,
                                        const QString &status,
                                        const QString &modelPath,
                                        const QString &metricsPath,
                                        const QString &message,
                                        double precision,
                                        double recall,
                                        double map50,
                                        double map5095,
                                        const QString &runDir,
                                        const QString &resultsImagePath,
                                        const QString &argsPath)
{
    // 训练收尾时保存模型、指标 CSV、训练目录、结果图和最终评估数值，供历史追踪和后续分析使用。
    if (runId < 0) {
        return false;
    }

    QSqlQuery query(database);
    query.prepare("UPDATE training_runs "
                  "SET finished_at = ?, status = ?, model_path = ?, metrics_path = ?, "
                  "precision = ?, recall = ?, map50 = ?, map5095 = ?, "
                  "run_dir = ?, results_image_path = ?, args_path = ?, message = ? "
                  "WHERE id = ?");
    query.addBindValue(nowIso());
    query.addBindValue(status);
    query.addBindValue(modelPath);
    query.addBindValue(metricsPath);
    query.addBindValue(precision);
    query.addBindValue(recall);
    query.addBindValue(map50);
    query.addBindValue(map5095);
    query.addBindValue(runDir);
    query.addBindValue(resultsImagePath);
    query.addBindValue(argsPath);
    query.addBindValue(message);
    query.addBindValue(runId);

    if (!query.exec()) {
        errorMessage = query.lastError().text();
        return false;
    }

    return true;
}

int DatabaseManager::createQuantizationRun(const QString &sourceModel,
                                           const QString &outputModel,
                                           const QString &dataYaml,
                                           const QString &precision)
{
    // 量化任务同样采用“先创建 running 记录，结束后更新状态”的流程，便于失败时也留下诊断线索。
    QSqlQuery query(database);
    query.prepare("INSERT INTO quantization_runs "
                  "(source_model, output_model, data_yaml, precision, started_at, status) "
                  "VALUES (?, ?, ?, ?, ?, ?)");
    query.addBindValue(sourceModel);
    query.addBindValue(outputModel);
    query.addBindValue(dataYaml);
    query.addBindValue(precision);
    query.addBindValue(nowIso());
    query.addBindValue("running");

    if (!query.exec()) {
        errorMessage = query.lastError().text();
        return -1;
    }

    return query.lastInsertId().toInt();
}

bool DatabaseManager::finishQuantizationRun(int runId, const QString &status, const QString &message)
{
    if (runId < 0) {
        return false;
    }

    QSqlQuery query(database);
    query.prepare("UPDATE quantization_runs "
                  "SET finished_at = ?, status = ?, message = ? "
                  "WHERE id = ?");
    query.addBindValue(nowIso());
    query.addBindValue(status);
    query.addBindValue(message);
    query.addBindValue(runId);

    if (!query.exec()) {
        errorMessage = query.lastError().text();
        return false;
    }

    return true;
}

int DatabaseManager::createInferenceRun(const QString &modelPath, const QString &imagePath)
{
    // 每次推理都单独建任务记录，检测框明细通过 detections 表按 inference_run_id 关联回来。
    QSqlQuery query(database);
    query.prepare("INSERT INTO inference_runs "
                  "(model_path, image_path, started_at, status) "
                  "VALUES (?, ?, ?, ?)");
    query.addBindValue(modelPath);
    query.addBindValue(imagePath);
    query.addBindValue(nowIso());
    query.addBindValue("running");

    if (!query.exec()) {
        errorMessage = query.lastError().text();
        return -1;
    }

    return query.lastInsertId().toInt();
}

bool DatabaseManager::addDetection(int inferenceRunId,
                                   int classId,
                                   const QString &className,
                                   double confidence,
                                   double x,
                                   double y,
                                   double width,
                                   double height)
{
    // 保存单个检测框的类别、置信度和像素坐标；界面历史页会按置信度倒序读取这些记录。
    if (inferenceRunId < 0) {
        return false;
    }

    QSqlQuery query(database);
    query.prepare("INSERT INTO detections "
                  "(inference_run_id, class_id, class_name, confidence, x, y, width, height) "
                  "VALUES (?, ?, ?, ?, ?, ?, ?, ?)");
    query.addBindValue(inferenceRunId);
    query.addBindValue(classId);
    query.addBindValue(className);
    query.addBindValue(confidence);
    query.addBindValue(x);
    query.addBindValue(y);
    query.addBindValue(width);
    query.addBindValue(height);

    if (!query.exec()) {
        errorMessage = query.lastError().text();
        return false;
    }

    return true;
}

bool DatabaseManager::finishInferenceRun(int runId, const QString &status, const QString &message)
{
    if (runId < 0) {
        return false;
    }

    QSqlQuery query(database);
    query.prepare("UPDATE inference_runs "
                  "SET finished_at = ?, status = ?, message = ? "
                  "WHERE id = ?");
    query.addBindValue(nowIso());
    query.addBindValue(status);
    query.addBindValue(message);
    query.addBindValue(runId);

    if (!query.exec()) {
        errorMessage = query.lastError().text();
        return false;
    }

    return true;
}

QList<InferenceRunRecord> DatabaseManager::inferenceRuns(int limit)
{
    // 历史列表只展示任务摘要，并通过 LEFT JOIN 统计每次推理产生了多少检测目标。
    QList<InferenceRunRecord> records;

    QSqlQuery query(database);
    query.prepare("SELECT r.id, r.model_path, r.image_path, r.started_at, "
                  "r.finished_at, r.status, COALESCE(r.message, ''), COUNT(d.id) "
                  "FROM inference_runs r "
                  "LEFT JOIN detections d ON d.inference_run_id = r.id "
                  "GROUP BY r.id "
                  "ORDER BY r.started_at DESC, r.id DESC "
                  "LIMIT ?");
    query.addBindValue(limit);

    if (!query.exec()) {
        errorMessage = query.lastError().text();
        return records;
    }

    while (query.next()) {
        InferenceRunRecord record;
        record.id = query.value(0).toInt();
        record.modelPath = query.value(1).toString();
        record.imagePath = query.value(2).toString();
        record.startedAt = query.value(3).toString();
        record.finishedAt = query.value(4).toString();
        record.status = query.value(5).toString();
        record.message = query.value(6).toString();
        record.detectionCount = query.value(7).toInt();
        records.append(record);
    }

    return records;
}

QList<DetectionRecord> DatabaseManager::detectionsForRun(int inferenceRunId)
{
    // 用户在历史页选中某次推理后，再按任务 ID 拉取该次推理的检测框详情。
    QList<DetectionRecord> records;

    QSqlQuery query(database);
    query.prepare("SELECT id, class_id, class_name, confidence, x, y, width, height "
                  "FROM detections "
                  "WHERE inference_run_id = ? "
                  "ORDER BY confidence DESC, id ASC");
    query.addBindValue(inferenceRunId);

    if (!query.exec()) {
        errorMessage = query.lastError().text();
        return records;
    }

    while (query.next()) {
        DetectionRecord record;
        record.id = query.value(0).toInt();
        record.classId = query.value(1).toInt();
        record.className = query.value(2).toString();
        record.confidence = query.value(3).toDouble();
        record.x = query.value(4).toDouble();
        record.y = query.value(5).toDouble();
        record.width = query.value(6).toDouble();
        record.height = query.value(7).toDouble();
        records.append(record);
    }

    return records;
}

QString DatabaseManager::nowIso() const
{
    return QDateTime::currentDateTime().toString(Qt::ISODate);
}
