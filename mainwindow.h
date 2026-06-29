#ifndef MAINWINDOW_H
#define MAINWINDOW_H

#include <QMainWindow>
#include <QGraphicsView>
#include <QListWidget>
#include <QPushButton>
#include <QTextEdit>
#include <QComboBox>
#include <QSpinBox>
#include <QDoubleSpinBox>
#include <QLineEdit>
#include <QTabWidget>
#include <QTableWidget>
#include <QVector>
#include <QProgressBar>
#include <QDateTime>
#include <QVBoxLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QGroupBox>
#include <QCheckBox>
#include <QProcess>
#include <QStringList>
#include <QGraphicsView>
#include <QGraphicsScene>
#include <QGraphicsTextItem>
#include <QFileDialog>
#include <QRegularExpression>
#include "database.h"
#include "myscene.h"

class MainWindow : public QMainWindow
{
    Q_OBJECT

public:
    MainWindow(QWidget *parent = nullptr);
    ~MainWindow(); // 析构函数声明

private slots:
    // UI 交互槽函数
    void openImage();
    void openImageFolder();
    void loadPreviousImage();
    void loadNextImage();
    void saveCurrentLabelFile();
    void exportLabels();
    void startTraining();
    void onBoxDrawn(QGraphicsRectItem *rectItem);
    void deleteSelectedAnnotation();
    void changeSelectedAnnotationClass();
    void addClassName();
    void deleteClassName();
    void onLabelListCurrentRowChanged(int row);
    void onAnnotationTableCurrentCellChanged(int row, int column);
    void onSceneSelectionChanged();
    void applyAnnotationGeometry();
    void zoomInView();
    void zoomOutView();
    void resetActiveView();
    void rotateLeftView();
    void rotateRightView();

    // Python 进程日志槽函数
    void readPythonOutput();
    void readPythonError();
    void processFinished(int exitCode, QProcess::ExitStatus exitStatus);

    void selectDataset();
    void selectTrainImagesDir();
    void selectValImagesDir();
    void selectBaseModel();

    // 量化相关
    void selectQuantWeights();
    void selectQuantDataset();
    void startQuantization();
    void readQuantOutput();
    void quantizationFinished(int exitCode, QProcess::ExitStatus exitStatus);

    // 推理相关
    void selectInferModel();
    void selectInferImage();
    void runInference();
    void readInferOutput();
    void inferenceFinished(int exitCode, QProcess::ExitStatus exitStatus);

    // 历史记录相关
    void refreshHistory();
    void loadHistoryDetections(int row, int column);


private:
    void setupModernUI(); // 一键生成 UI
    void initializeDatabase();
    QString appDir() const;
    QString scriptPath(const QString &scriptName) const;
    QString pythonPath() const;
    QString defaultWeightsPath() const;
    QString quantizedWeightsPath() const;
    QString cleanProcessText(const QByteArray &data) const;
    bool startPython(QProcess *process, const QString &scriptName, const QStringList &arguments, QTextEdit *log);
    QTableWidgetItem *readOnlyItem(const QString &text) const;
    QGraphicsView *activeGraphicsView() const;
    QStringList collectImageFiles(const QString &dirPath) const;
    bool loadImageFile(const QString &fileName, bool loadExistingLabels);
    bool loadDatasetImage(int index);
    bool autoSaveCurrentLabels();
    bool saveLabelsToPath(const QString &txtPath, bool showMessage);
    bool loadLabelsForCurrentImage();
    void refreshAnnotationTable();
    void selectAnnotationRow(int row);
    void syncCurrentGeometryControls();
    QRectF annotationSceneRect(QGraphicsRectItem *item) const;
    void setAnnotationSceneRect(int index, const QRectF &sceneRect);
    void syncAnnotationFromItem(int index);
    void syncAllAnnotationRects();
    void onAnnotationInteractionFinished();
    void updateImageNavigationStatus();
    bool loadClassNamesFromYaml(const QString &yamlPath, QStringList *names, QString *errorMessage = nullptr) const;
    void applyClassNames(const QStringList &names, const QString &source);
    int selectedAnnotationIndex() const;
    QRectF currentAnnotationRect(int index) const;
    void updateAnnotationStatus();
    QString trainingDataYamlPath() const;
    bool writeGeneratedTrainingYaml(QString *yamlPath, QString *errorMessage) const;
    bool parseTrainingMetrics(const QString &csvPath,
                              double *precision,
                              double *recall,
                              double *map50,
                              double *map5095) const;
    bool parseTrainingMetricHistory(const QString &csvPath,
                                    QVector<double> *epochs,
                                    QVector<double> *precision,
                                    QVector<double> *recall,
                                    QVector<double> *map50,
                                    QVector<double> *map5095) const;
    void updateTrainingSummary(double precision, double recall, double map50, double map5095);
    void updateTrainingProgressSummary(const QString &stage, const QString &detail = QString());
    bool updateTrainingProgressFromLine(const QString &line);
    void updateTrainingMetricsVisualization(const QString &csvPath);
    void resetTrainingMetricsVisualization(const QString &message);
    bool runCppQuantizedInference();
    QString inferenceImageFilter() const;
    void appendInferenceDetection(int classId,
                                  const QString &className,
                                  double confidence,
                                  double x,
                                  double y,
                                  double width,
                                  double height);

    QPushButton *btnSelectData; // 浏览按钮
    QSpinBox *spinBatch;        // 批量大小输入框

    // 核心控件指针
    QTabWidget *mainTabWidget;
    MyScene *scene;
    QGraphicsView *graphicsView;
    QListWidget *labelList;
    QListWidget *imageList;
    QTableWidget *annotationTable;
    QDoubleSpinBox *spinAnnoX;
    QDoubleSpinBox *spinAnnoY;
    QDoubleSpinBox *spinAnnoW;
    QDoubleSpinBox *spinAnnoH;
    QPushButton *btnApplyGeometry;
    QPushButton *btnOpenFolder;
    QPushButton *btnPrevImage;
    QPushButton *btnNextImage;
    QPushButton *btnSaveLabel;

    QLineEdit *editDataPath;
    QLineEdit *editTrainImagesPath;
    QLineEdit *editValImagesPath;
    QLineEdit *editBaseModelPath;
    QSpinBox *spinEpoch;
    QSpinBox *spinImageSize;
    QDoubleSpinBox *spinLearningRate;
    QComboBox *comboDevice;
    QComboBox *comboOptimizer;
    QTextEdit *textLog;
    QTextEdit *trainingSummary;
    QProgressBar *trainingProgressBar;
    QTableWidget *trainingMetricsTable;
    QGraphicsView *trainingMetricsView;
    QGraphicsScene *trainingMetricsScene;
    QPushButton *btnTrain; // 启动按钮

    QProcess *pythonProcess; // Python 进程核心

    // 图像数据记录
    QString currentImgPath;
    int currentImgWidth;
    int currentImgHeight;
    QString currentDatasetDir;
    QStringList datasetImages;
    int currentImageIndex = -1;
    bool suppressAnnotationSelection = false;
    QList<QRectF> rectList;
    QList<QGraphicsRectItem *> annotationItems;
    QList<QGraphicsTextItem *> annotationTextItems;
    QStringList classNames;


    // --- 量化页面控件 ---
    QWidget *tabQuantization;
    QLineEdit *editQuantWeightsPath;
    QPushButton *btnSelectQuantWeights;
    QLineEdit *editQuantDataPath;
    QPushButton *btnSelectQuantData;
    QCheckBox *checkInt8;
    QPushButton *btnQuantize;
    QTextEdit *quantLog;
    QProcess *quantProcess;

    // --- 推理页面控件 ---
    QWidget *tabInference;
    QString inferImgPath; // 保存待推理的图片路径
    QLineEdit *editInferModelPath;
    QLineEdit *editInferImgPath;
    QPushButton *btnSelectInferModel;
    QPushButton *btnSelectInferImg;
    QPushButton *btnInfer;
    QComboBox *comboInferEngine;
    QDoubleSpinBox *spinInferConf;
    QGraphicsView *inferView;   // 用于显示图片和画框
    QGraphicsScene *inferScene;
    QTableWidget *inferResultTable;
    QTextEdit *inferLog;
    QProcess *inferProcess;

    // --- 历史记录页面控件 ---
    QWidget *tabHistory;
    QPushButton *btnRefreshHistory;
    QTableWidget *historyTable;
    QTableWidget *historyDetectionTable;
    QTextEdit *historyDetail;

    DatabaseManager databaseManager;
    int currentTrainingRunId = -1;
    int currentQuantizationRunId = -1;
    int currentInferenceRunId = -1;
    QString currentTrainingModelPath;
    QString currentTrainingMetricsPath;
    QString currentTrainingRunDir;
    QString currentTrainingResultsImagePath;
    QString currentTrainingArgsPath;
    QString currentTrainingDataPath;
    QString currentTrainingBaseModel;
    QString currentTrainingDevice;
    QString currentTrainingLatestLine;
    QDateTime currentTrainingStartedAt;
    int currentTrainingTotalEpochs = 0;
    int currentTrainingCurrentEpoch = 0;
    double currentTrainingPrecision = -1.0;
    double currentTrainingRecall = -1.0;
    double currentTrainingMap50 = -1.0;
    double currentTrainingMap5095 = -1.0;
    QString currentQuantizedModelPath;
    QString currentInferenceModelPath;
};

#endif // MAINWINDOW_H
