#include "mainwindow.h"
#include "onnxdetector.h"
#include <QFileDialog>
#include <QInputDialog>
#include <QMessageBox>
#include <QTextStream>
#include <QFileInfo>
#include <QCoreApplication>
#include <QDateTime>
#include <QDir>
#include <QHeaderView>
#include <QAbstractItemView>
#include <QProcessEnvironment>
#include <QRegularExpression>
#include <QSplitter>
#include <QMenuBar>
#include <QToolBar>
#include <QStatusBar>
#include <QAction>
#include <QGraphicsItem>
#include <QGraphicsPixmapItem>
#include <QGraphicsLineItem>
#include <QPen>
#include <QBrush>
#include <QColor>
#include <QTextCursor>
#include <QSignalBlocker>
#include <QMap>
#include <algorithm>

MainWindow::MainWindow(QWidget *parent) : QMainWindow(parent)
{
    this->resize(1100, 750);
    classNames = {"dress", "pants", "shirt", "short", "skirt", "sweater", "tshirt"};
    this->setWindowTitle("服装检测系统");

    // 1. 生成界面
    setupModernUI();
    initializeDatabase();

    // 2. 绑定画板信号
    connect(scene, &MyScene::boxDrawn, this, &MainWindow::onBoxDrawn);

    // 3. 初始化并绑定 Python 进程信号
    pythonProcess = new QProcess(this);
    connect(pythonProcess, &QProcess::readyReadStandardOutput, this, &MainWindow::readPythonOutput);
    connect(pythonProcess, &QProcess::readyReadStandardError, this, &MainWindow::readPythonError);
    connect(pythonProcess, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this, &MainWindow::processFinished);
}

// 解决报错的关键：析构函数的实现
MainWindow::~MainWindow()
{
    if(pythonProcess->state() == QProcess::Running) {
        pythonProcess->kill(); // 退出软件时关掉后台 Python
    }
    if(quantProcess->state() == QProcess::Running) {
        quantProcess->kill();
    }
    if(inferProcess->state() == QProcess::Running) {
        inferProcess->kill();
    }
}

void MainWindow::setupModernUI()
{
    // === 亮色主题 QSS ===
    this->setStyleSheet(
        "QMainWindow { background-color: #F5F7FA; }"
        "QLabel { color: #303133; font-size: 14px; font-weight: bold; }"
        "QGroupBox { color: #409EFF; font-weight: bold; border: 1px solid #DCDFE6; border-radius: 6px; margin-top: 15px; }"
        "QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; background-color: #F5F7FA; }"
        "QPushButton { background-color: #409EFF; color: white; border: none; border-radius: 4px; padding: 8px 15px; font-weight: bold; }"
        "QPushButton:hover { background-color: #66B1FF; }"
        "QPushButton:disabled { background-color: #A0CFFF; }"
        "QGraphicsView { border: 2px dashed #C0C4CC; background-color: #FFFFFF; border-radius: 6px; }"
        "QListWidget { background-color: #FFFFFF; color: #303133; border: 1px solid #DCDFE6; border-radius: 4px; }"
        "QTabWidget::pane { border: 1px solid #DCDFE6; background: #FFFFFF; border-radius: 6px; }"
        "QTabBar::tab { background: #E4E7ED; color: #909399; padding: 8px 20px; border: 1px solid #DCDFE6; border-bottom: none; border-top-left-radius: 4px; border-top-right-radius: 4px; margin-right: 2px; }"
        "QTabBar::tab:selected { background: #FFFFFF; color: #409EFF; font-weight: bold; border-bottom: 2px solid #409EFF; }"
        // 把 QSpinBox 独立出来，将其 padding 改为 2px，这样就不会挤坏原生的上下按钮了
        "QLineEdit, QComboBox { background-color: #FFFFFF; color: #303133; border: 1px solid #DCDFE6; padding: 6px; border-radius: 4px; }"
        "QSpinBox { background-color: #FFFFFF; color: #303133; border: 1px solid #DCDFE6; padding: 2px; border-radius: 4px; }"
        );

    QMenu *fileMenu = menuBar()->addMenu("文件");
    QAction *openImageAction = fileMenu->addAction("打开图片");
    QAction *refreshHistoryAction = fileMenu->addAction("刷新历史记录");
    connect(openImageAction, &QAction::triggered, this, &MainWindow::openImage);
    connect(refreshHistoryAction, &QAction::triggered, this, &MainWindow::refreshHistory);

    QToolBar *imageToolBar = addToolBar("图像工具");
    imageToolBar->setMovable(false);
    imageToolBar->setToolButtonStyle(Qt::ToolButtonTextOnly);
    imageToolBar->addWidget(new QLabel("图像工具："));
    imageToolBar->addAction(openImageAction);
    imageToolBar->addSeparator();
    QAction *zoomInAction = imageToolBar->addAction("放大");
    QAction *zoomOutAction = imageToolBar->addAction("缩小");
    QAction *resetViewAction = imageToolBar->addAction("适应窗口");
    QAction *rotateLeftAction = imageToolBar->addAction("左旋");
    QAction *rotateRightAction = imageToolBar->addAction("右旋");
    imageToolBar->addSeparator();
    imageToolBar->addAction(refreshHistoryAction);
    connect(zoomInAction, &QAction::triggered, this, &MainWindow::zoomInView);
    connect(zoomOutAction, &QAction::triggered, this, &MainWindow::zoomOutView);
    connect(resetViewAction, &QAction::triggered, this, &MainWindow::resetActiveView);
    connect(rotateLeftAction, &QAction::triggered, this, &MainWindow::rotateLeftView);
    connect(rotateRightAction, &QAction::triggered, this, &MainWindow::rotateRightView);
    statusBar()->showMessage("系统就绪");

    QWidget *centralWidget = new QWidget(this);
    setCentralWidget(centralWidget);
    QVBoxLayout *mainLayout = new QVBoxLayout(centralWidget);

    mainTabWidget = new QTabWidget(this);
    mainLayout->addWidget(mainTabWidget);

    // === Tab 1: 数据标注 ===
    QWidget *tabAnnotation = new QWidget();
    tabAnnotation->setStyleSheet("background-color: #FFFFFF;");
    QHBoxLayout *annoLayout = new QHBoxLayout(tabAnnotation);
    annoLayout->setContentsMargins(15, 15, 15, 15);

    scene = new MyScene(this);
    graphicsView = new QGraphicsView(scene);
    graphicsView->setDragMode(QGraphicsView::NoDrag);
    graphicsView->setTransformationAnchor(QGraphicsView::AnchorUnderMouse);
    annoLayout->addWidget(graphicsView, 3);

    QVBoxLayout *rightPanel = new QVBoxLayout();

    btnOpenFolder = new QPushButton("打开图片文件夹");
    btnOpenFolder->setMinimumHeight(38);
    btnOpenFolder->setCursor(Qt::PointingHandCursor);
    btnOpenFolder->setStyleSheet("background-color: #409EFF; color: white; font-weight: bold; border-radius: 6px;");

    QPushButton *btnOpen = new QPushButton("打开单张图片");
    btnOpen->setMinimumHeight(38);
    btnOpen->setCursor(Qt::PointingHandCursor);
    btnOpen->setStyleSheet("background-color: #409EFF; color: white; font-weight: bold; border-radius: 6px;");

    QHBoxLayout *navLayout = new QHBoxLayout();
    btnPrevImage = new QPushButton("上一张");
    btnNextImage = new QPushButton("下一张");
    btnSaveLabel = new QPushButton("保存当前标签");
    btnPrevImage->setStyleSheet("background-color: #909399; color: white; border-radius: 4px; padding: 6px 10px;");
    btnNextImage->setStyleSheet("background-color: #909399; color: white; border-radius: 4px; padding: 6px 10px;");
    btnSaveLabel->setStyleSheet("background-color: #67C23A; color: white; border-radius: 4px; padding: 6px 10px;");
    navLayout->addWidget(btnPrevImage);
    navLayout->addWidget(btnNextImage);
    navLayout->addWidget(btnSaveLabel);

    QGroupBox *groupImages = new QGroupBox("数据集图片列表");
    QVBoxLayout *imageListLayout = new QVBoxLayout(groupImages);
    imageList = new QListWidget();
    imageList->setMinimumHeight(110);
    imageListLayout->addWidget(imageList);

    QGroupBox *groupList = new QGroupBox("已标注对象 / 坐标列表");
    QVBoxLayout *listLayout = new QVBoxLayout(groupList);
    labelList = new QListWidget();
    labelList->setMaximumHeight(90);
    listLayout->addWidget(labelList);

    annotationTable = new QTableWidget();
    annotationTable->setColumnCount(6);
    annotationTable->setHorizontalHeaderLabels({"类别", "X", "Y", "宽", "高", "ID"});
    annotationTable->setSelectionBehavior(QAbstractItemView::SelectRows);
    annotationTable->setSelectionMode(QAbstractItemView::SingleSelection);
    annotationTable->setEditTriggers(QAbstractItemView::NoEditTriggers);
    annotationTable->verticalHeader()->setVisible(false);
    annotationTable->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
    annotationTable->setMinimumHeight(120);
    listLayout->addWidget(annotationTable);

    QGroupBox *groupGeometry = new QGroupBox("标注框坐标编辑 / Resize");
    QGridLayout *geomLayout = new QGridLayout(groupGeometry);
    spinAnnoX = new QDoubleSpinBox();
    spinAnnoY = new QDoubleSpinBox();
    spinAnnoW = new QDoubleSpinBox();
    spinAnnoH = new QDoubleSpinBox();
    for (QDoubleSpinBox *spin : {spinAnnoX, spinAnnoY, spinAnnoW, spinAnnoH}) {
        spin->setRange(0.0, 100000.0);
        spin->setDecimals(1);
        spin->setSingleStep(1.0);
    }
    btnApplyGeometry = new QPushButton("应用坐标/尺寸");
    btnApplyGeometry->setStyleSheet("background-color: #E6A23C; color: white; border-radius: 4px; padding: 6px 10px;");
    geomLayout->addWidget(new QLabel("X:"), 0, 0);
    geomLayout->addWidget(spinAnnoX, 0, 1);
    geomLayout->addWidget(new QLabel("Y:"), 0, 2);
    geomLayout->addWidget(spinAnnoY, 0, 3);
    geomLayout->addWidget(new QLabel("宽:"), 1, 0);
    geomLayout->addWidget(spinAnnoW, 1, 1);
    geomLayout->addWidget(new QLabel("高:"), 1, 2);
    geomLayout->addWidget(spinAnnoH, 1, 3);
    geomLayout->addWidget(btnApplyGeometry, 2, 0, 1, 4);

    QPushButton *btnChangeAnnotation = new QPushButton("修改类别");
    QPushButton *btnDeleteAnnotation = new QPushButton("删除选中框");
    QPushButton *btnAddClass = new QPushButton("新增类别");
    QPushButton *btnDeleteClass = new QPushButton("删除类别");
    QPushButton *btnExport = new QPushButton("导出 YOLO 标签");
    btnExport->setMinimumHeight(38);
    btnExport->setCursor(Qt::PointingHandCursor);
    btnExport->setStyleSheet("background-color: #67C23A; color: white; font-weight: bold; border-radius: 6px;");

    connect(btnOpen, &QPushButton::clicked, this, &MainWindow::openImage);
    connect(btnOpenFolder, &QPushButton::clicked, this, &MainWindow::openImageFolder);
    connect(btnPrevImage, &QPushButton::clicked, this, &MainWindow::loadPreviousImage);
    connect(btnNextImage, &QPushButton::clicked, this, &MainWindow::loadNextImage);
    connect(btnSaveLabel, &QPushButton::clicked, this, &MainWindow::saveCurrentLabelFile);
    connect(btnExport, &QPushButton::clicked, this, &MainWindow::exportLabels);
    connect(btnApplyGeometry, &QPushButton::clicked, this, &MainWindow::applyAnnotationGeometry);
    connect(btnChangeAnnotation, &QPushButton::clicked, this, &MainWindow::changeSelectedAnnotationClass);
    connect(btnDeleteAnnotation, &QPushButton::clicked, this, &MainWindow::deleteSelectedAnnotation);
    connect(btnAddClass, &QPushButton::clicked, this, &MainWindow::addClassName);
    connect(btnDeleteClass, &QPushButton::clicked, this, &MainWindow::deleteClassName);
    connect(labelList, &QListWidget::currentRowChanged, this, &MainWindow::onLabelListCurrentRowChanged);
    connect(annotationTable, &QTableWidget::cellClicked, this, &MainWindow::onAnnotationTableCurrentCellChanged);
    connect(scene, &QGraphicsScene::selectionChanged, this, &MainWindow::onSceneSelectionChanged);
    connect(imageList, &QListWidget::currentRowChanged, [this](int row) {
        if (row >= 0 && row != currentImageIndex) {
            loadDatasetImage(row);
        }
    });

    listLayout->addWidget(btnChangeAnnotation);
    listLayout->addWidget(btnDeleteAnnotation);
    listLayout->addWidget(btnAddClass);
    listLayout->addWidget(btnDeleteClass);

    rightPanel->addWidget(btnOpenFolder);
    rightPanel->addWidget(btnOpen);
    rightPanel->addLayout(navLayout);
    rightPanel->addWidget(groupImages);
    rightPanel->addWidget(groupList);
    rightPanel->addWidget(groupGeometry);
    rightPanel->addWidget(btnExport);
    annoLayout->addLayout(rightPanel, 1);

    mainTabWidget->addTab(tabAnnotation, "🎯 数据标注工作台");

    // === Tab 2: 模型训练 ===
    QWidget *tabTraining = new QWidget();
    tabTraining->setStyleSheet("background-color: #FFFFFF;");
    QVBoxLayout *trainLayout = new QVBoxLayout(tabTraining);
    trainLayout->setContentsMargins(20, 20, 20, 20);

    QGroupBox *groupConfig = new QGroupBox("引擎参数配置");
    QGridLayout *configLayout = new QGridLayout(groupConfig);
    configLayout->setSpacing(15);

    // --- 第 0 行：数据集路径与浏览按钮 ---
    configLayout->addWidget(new QLabel("数据集 (yaml):"), 0, 0);
    QHBoxLayout *dataPathLayout = new QHBoxLayout(); // 用水平布局把输入框和按钮放在一起
    editDataPath = new QLineEdit();
    editDataPath->setPlaceholderText("请点击右侧按钮选择 data.yaml...");
    btnSelectData = new QPushButton("📂 浏览");
    btnSelectData->setCursor(Qt::PointingHandCursor);
    btnSelectData->setStyleSheet("background-color: #909399; color: white; border-radius: 4px; padding: 6px 15px;");
    dataPathLayout->addWidget(editDataPath);
    dataPathLayout->addWidget(btnSelectData);
    configLayout->addLayout(dataPathLayout, 0, 1);

    // --- 第 1 行：新增批量大小 (Batch Size) ---
    configLayout->addWidget(new QLabel("批量大小 (Batch):"), 1, 0);
    spinBatch = new QSpinBox();
    spinBatch->setRange(1, 128);
    spinBatch->setValue(4); // 默认设为 4，对 CPU 训练比较友好
    configLayout->addWidget(spinBatch, 1, 1);

    // --- 第 2 行：训练轮数 (Epochs) ---
    configLayout->addWidget(new QLabel("训练轮数 (Epochs):"), 2, 0);
    spinEpoch = new QSpinBox();
    spinEpoch->setRange(1, 1000);
    spinEpoch->setValue(5);
    configLayout->addWidget(spinEpoch, 2, 1);

    configLayout->addWidget(new QLabel("训练集图片目录:"), 3, 0);
    QHBoxLayout *trainImagesLayout = new QHBoxLayout();
    editTrainImagesPath = new QLineEdit();
    editTrainImagesPath->setPlaceholderText("可选：选择后自动生成训练 data.yaml");
    QPushButton *btnSelectTrainImages = new QPushButton("浏览");
    btnSelectTrainImages->setStyleSheet("background-color: #909399; color: white; border-radius: 4px; padding: 6px 15px;");
    trainImagesLayout->addWidget(editTrainImagesPath);
    trainImagesLayout->addWidget(btnSelectTrainImages);
    configLayout->addLayout(trainImagesLayout, 3, 1);

    configLayout->addWidget(new QLabel("验证集图片目录:"), 4, 0);
    QHBoxLayout *valImagesLayout = new QHBoxLayout();
    editValImagesPath = new QLineEdit();
    editValImagesPath->setPlaceholderText("可选：选择后自动生成训练 data.yaml");
    QPushButton *btnSelectValImages = new QPushButton("浏览");
    btnSelectValImages->setStyleSheet("background-color: #909399; color: white; border-radius: 4px; padding: 6px 15px;");
    valImagesLayout->addWidget(editValImagesPath);
    valImagesLayout->addWidget(btnSelectValImages);
    configLayout->addLayout(valImagesLayout, 4, 1);

    configLayout->addWidget(new QLabel("基础模型:"), 5, 0);
    QHBoxLayout *baseModelLayout = new QHBoxLayout();
    editBaseModelPath = new QLineEdit("yolov8n.pt");
    editBaseModelPath->setPlaceholderText("例如 yolov8n.pt 或本地 .pt 权重");
    QPushButton *btnSelectBaseModel = new QPushButton("浏览");
    btnSelectBaseModel->setStyleSheet("background-color: #909399; color: white; border-radius: 4px; padding: 6px 15px;");
    baseModelLayout->addWidget(editBaseModelPath);
    baseModelLayout->addWidget(btnSelectBaseModel);
    configLayout->addLayout(baseModelLayout, 5, 1);

    configLayout->addWidget(new QLabel("图片尺寸 (imgsz):"), 6, 0);
    spinImageSize = new QSpinBox();
    spinImageSize->setRange(160, 1280);
    spinImageSize->setSingleStep(32);
    spinImageSize->setValue(640);
    configLayout->addWidget(spinImageSize, 6, 1);

    configLayout->addWidget(new QLabel("训练设备:"), 7, 0);
    comboDevice = new QComboBox();
    comboDevice->addItems({"cpu", "0"});
    comboDevice->setEditable(true);
    configLayout->addWidget(comboDevice, 7, 1);

    configLayout->addWidget(new QLabel("学习率 lr0:"), 8, 0);
    spinLearningRate = new QDoubleSpinBox();
    spinLearningRate->setDecimals(5);
    spinLearningRate->setRange(0.00001, 1.0);
    spinLearningRate->setSingleStep(0.0005);
    spinLearningRate->setValue(0.01);
    configLayout->addWidget(spinLearningRate, 8, 1);

    configLayout->addWidget(new QLabel("优化器:"), 9, 0);
    comboOptimizer = new QComboBox();
    comboOptimizer->addItems({"auto", "SGD", "Adam", "AdamW"});
    configLayout->addWidget(comboOptimizer, 9, 1);

    trainLayout->addWidget(groupConfig);

    btnTrain = new QPushButton("🚀 启动模型训练");
    btnTrain->setStyleSheet("background-color: #E6A23C; font-size: 15px; padding: 12px;");
    trainLayout->addWidget(btnTrain);
    connect(btnSelectData, &QPushButton::clicked, this, &MainWindow::selectDataset);
    connect(btnSelectTrainImages, &QPushButton::clicked, this, &MainWindow::selectTrainImagesDir);
    connect(btnSelectValImages, &QPushButton::clicked, this, &MainWindow::selectValImagesDir);
    connect(btnSelectBaseModel, &QPushButton::clicked, this, &MainWindow::selectBaseModel);
    connect(btnTrain, &QPushButton::clicked, this, &MainWindow::startTraining);

    QGroupBox *groupSummary = new QGroupBox("训练结果摘要");
    QVBoxLayout *summaryLayout = new QVBoxLayout(groupSummary);
    trainingSummary = new QTextEdit();
    trainingSummary->setReadOnly(true);
    trainingSummary->setMaximumHeight(150);
    trainingSummary->setStyleSheet("background-color: #F8FAFC; color: #303133; border: 1px solid #DCDFE6; border-radius: 4px;");
    trainingSummary->setPlainText("尚未开始训练。训练完成后会显示模型路径、results.csv、Precision、Recall、mAP50 和 mAP50-95。");
    trainingProgressBar = new QProgressBar();
    trainingProgressBar->setRange(0, 100);
    trainingProgressBar->setValue(0);
    trainingProgressBar->setFormat("等待训练");
    trainingProgressBar->setTextVisible(true);
    summaryLayout->addWidget(trainingSummary);
    summaryLayout->addWidget(trainingProgressBar);
    trainLayout->addWidget(groupSummary);

    QGroupBox *groupMetrics = new QGroupBox("训练指标可视化");
    QVBoxLayout *metricsLayout = new QVBoxLayout(groupMetrics);
    trainingMetricsTable = new QTableWidget(1, 4);
    trainingMetricsTable->setHorizontalHeaderLabels({"Precision", "Recall", "mAP50", "mAP50-95"});
    trainingMetricsTable->verticalHeader()->setVisible(false);
    trainingMetricsTable->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
    trainingMetricsTable->setEditTriggers(QAbstractItemView::NoEditTriggers);
    trainingMetricsTable->setSelectionMode(QAbstractItemView::NoSelection);
    trainingMetricsTable->setMaximumHeight(60);
    trainingMetricsView = new QGraphicsView();
    trainingMetricsScene = new QGraphicsScene(trainingMetricsView);
    trainingMetricsView->setScene(trainingMetricsScene);
    trainingMetricsView->setMinimumHeight(180);
    trainingMetricsView->setStyleSheet("background-color: #FFFFFF; border: 1px solid #DCDFE6;");
    metricsLayout->addWidget(trainingMetricsTable);
    metricsLayout->addWidget(trainingMetricsView);
    trainLayout->addWidget(groupMetrics);
    resetTrainingMetricsVisualization("训练完成后显示 Precision、Recall、mAP50 与 mAP50-95 曲线。");

    QGroupBox *groupLog = new QGroupBox("实时训练日志");
    QVBoxLayout *logLayout = new QVBoxLayout(groupLog);
    textLog = new QTextEdit();
    textLog->setReadOnly(true);
    textLog->setStyleSheet("background-color: #282C34; color: #98C379; font-family: Consolas; font-size: 13px;");
    textLog->append(">> 系统初始化就绪，等待分配任务...");
    logLayout->addWidget(textLog);
    trainLayout->addWidget(groupLog);

    mainTabWidget->addTab(tabTraining, "⚙️ 模型训练中心");

    // ==========================================
    // 1. 构建【模型量化中心】 Tab
    // ==========================================
    tabQuantization = new QWidget();
    QVBoxLayout *quantMainLayout = new QVBoxLayout(tabQuantization);
    quantMainLayout->setSpacing(15);

    QGroupBox *groupQuantConfig = new QGroupBox("量化引擎配置");
    QGridLayout *quantConfigLayout = new QGridLayout(groupQuantConfig);
    quantConfigLayout->setSpacing(15);

    quantConfigLayout->addWidget(new QLabel("待量化模型:"), 0, 0);
    editQuantWeightsPath = new QLineEdit();
    editQuantWeightsPath->setPlaceholderText("请选择训练得到的 best.pt，避免自动猜测模型路径...");
    btnSelectQuantWeights = new QPushButton("📂 浏览");
    btnSelectQuantWeights->setStyleSheet("background-color: #909399; color: white; border-radius: 4px; padding: 6px 15px;");
    quantConfigLayout->addWidget(editQuantWeightsPath, 0, 1);
    quantConfigLayout->addWidget(btnSelectQuantWeights, 0, 2);

    quantConfigLayout->addWidget(new QLabel("数据集 (yaml):"), 1, 0);
    editQuantDataPath = new QLineEdit();
    editQuantDataPath->setPlaceholderText("请选择用于 INT8 校准的 data.yaml...");
    btnSelectQuantData = new QPushButton("📂 浏览");
    btnSelectQuantData->setStyleSheet("background-color: #909399; color: white; border-radius: 4px; padding: 6px 15px;");
    quantConfigLayout->addWidget(editQuantDataPath, 1, 1);
    quantConfigLayout->addWidget(btnSelectQuantData, 1, 2);

    checkInt8 = new QCheckBox("开启 INT8 静态 QDQ 量化（ONNX Runtime）");
    checkInt8->setChecked(true);
    quantConfigLayout->addWidget(checkInt8, 2, 1, 1, 2);
    quantMainLayout->addWidget(groupQuantConfig);

    btnQuantize = new QPushButton("⚙️ 启动模型量化导出");
    btnQuantize->setStyleSheet("background-color: #E6A23C; color: white; font-weight: bold; padding: 10px; border-radius: 4px;");
    quantMainLayout->addWidget(btnQuantize);

    quantLog = new QTextEdit();
    quantLog->setReadOnly(true);
    quantLog->setStyleSheet("background-color: #282C34; color: #ABB2BF; font-family: Consolas; font-size: 13px;");
    quantLog->append(">> 量化系统就绪，等待分配任务...");
    quantMainLayout->addWidget(quantLog);

    mainTabWidget->addTab(tabQuantization, "⚙️ 模型量化中心");

    // ==========================================
    // 2. 构建【实战推理中枢】 Tab
    // ==========================================
    tabInference = new QWidget();
    QVBoxLayout *inferMainLayout = new QVBoxLayout(tabInference);
    inferMainLayout->setSpacing(10);

    QGroupBox *groupInferConfig = new QGroupBox("推理任务分配");
    QGridLayout *inferConfigLayout = new QGridLayout(groupInferConfig);
    inferConfigLayout->setSpacing(10);
    editInferModelPath = new QLineEdit();
    editInferModelPath->setPlaceholderText("默认自动使用量化后的 ONNX 模型，也可手动选择 .onnx/.pt 模型...");
    btnSelectInferModel = new QPushButton("选择模型");
    btnSelectInferModel->setStyleSheet("background-color: #909399; color: white; border-radius: 4px; padding: 6px 15px;");
    inferConfigLayout->addWidget(new QLabel("推理模型:"), 0, 0);
    inferConfigLayout->addWidget(editInferModelPath, 0, 1);
    inferConfigLayout->addWidget(btnSelectInferModel, 0, 2);

    editInferImgPath = new QLineEdit();
    editInferImgPath->setPlaceholderText("请选择一张待检测图片，支持 JPG/PNG/BMP/WEBP/TIFF...");
    btnSelectInferImg = new QPushButton("选择图片");
    btnSelectInferImg->setStyleSheet("background-color: #909399; color: white; border-radius: 4px; padding: 6px 15px;");
    inferConfigLayout->addWidget(new QLabel("待检图片:"), 1, 0);
    inferConfigLayout->addWidget(editInferImgPath, 1, 1);
    inferConfigLayout->addWidget(btnSelectInferImg, 1, 2);

    comboInferEngine = new QComboBox();
    comboInferEngine->addItems({"Python加载训练/ONNX模型", "C++ ONNX Runtime加载ONNX模型"});
    spinInferConf = new QDoubleSpinBox();
    spinInferConf->setRange(0.01, 0.99);
    spinInferConf->setSingleStep(0.05);
    spinInferConf->setDecimals(2);
    spinInferConf->setValue(0.25);
    inferConfigLayout->addWidget(new QLabel("推理方式:"), 2, 0);
    inferConfigLayout->addWidget(comboInferEngine, 2, 1);
    inferConfigLayout->addWidget(new QLabel("置信度:"), 2, 2);
    inferConfigLayout->addWidget(spinInferConf, 2, 3);
    inferMainLayout->addWidget(groupInferConfig);

    btnInfer = new QPushButton("👁️ 启动 AI 推理");
    btnInfer->setStyleSheet("background-color: #67C23A; color: white; font-weight: bold; padding: 10px; border-radius: 4px;");
    inferMainLayout->addWidget(btnInfer);

    // 图像显示区域与日志区域 (上下分割)
    inferScene = new QGraphicsScene(this);
    inferView = new QGraphicsView(inferScene);
    inferView->setDragMode(QGraphicsView::ScrollHandDrag);
    inferView->setTransformationAnchor(QGraphicsView::AnchorUnderMouse);
    inferView->setStyleSheet("background-color: #F2F6FC; border: 1px solid #DCDFE6;");
    inferMainLayout->addWidget(inferView, 3); // 占比 3

    inferResultTable = new QTableWidget();
    inferResultTable->setColumnCount(7);
    inferResultTable->setHorizontalHeaderLabels({"类别ID", "类别", "置信度", "X", "Y", "宽", "高"});
    inferResultTable->setSelectionBehavior(QAbstractItemView::SelectRows);
    inferResultTable->setEditTriggers(QAbstractItemView::NoEditTriggers);
    inferResultTable->verticalHeader()->setVisible(false);
    inferResultTable->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
    inferMainLayout->addWidget(inferResultTable, 1);

    inferLog = new QTextEdit();
    inferLog->setReadOnly(true);
    inferLog->setStyleSheet("background-color: #282C34; color: #ABB2BF; font-family: Consolas; font-size: 13px;");
    inferMainLayout->addWidget(inferLog, 1);  // 占比 1

    mainTabWidget->addTab(tabInference, "👁️ 实战推理中枢");

    // ==========================================
    // 3. 构建【历史记录查询】Tab
    // ==========================================
    tabHistory = new QWidget();
    QVBoxLayout *historyMainLayout = new QVBoxLayout(tabHistory);
    historyMainLayout->setSpacing(10);

    QHBoxLayout *historyToolLayout = new QHBoxLayout();
    QLabel *historyTitle = new QLabel("推理历史记录");
    historyTitle->setStyleSheet("font-size: 16px; color: #303133;");
    btnRefreshHistory = new QPushButton("刷新");
    btnRefreshHistory->setCursor(Qt::PointingHandCursor);
    btnRefreshHistory->setStyleSheet("background-color: #409EFF; color: white; border-radius: 4px; padding: 6px 18px;");
    historyToolLayout->addWidget(historyTitle);
    historyToolLayout->addStretch();
    historyToolLayout->addWidget(btnRefreshHistory);
    historyMainLayout->addLayout(historyToolLayout);

    historyTable = new QTableWidget();
    historyTable->setColumnCount(7);
    historyTable->setHorizontalHeaderLabels({"ID", "开始时间", "状态", "目标数", "图片路径", "模型路径", "备注"});
    historyTable->setSelectionBehavior(QAbstractItemView::SelectRows);
    historyTable->setSelectionMode(QAbstractItemView::SingleSelection);
    historyTable->setEditTriggers(QAbstractItemView::NoEditTriggers);
    historyTable->verticalHeader()->setVisible(false);
    historyTable->horizontalHeader()->setStretchLastSection(true);
    historyTable->horizontalHeader()->setSectionResizeMode(0, QHeaderView::ResizeToContents);
    historyTable->horizontalHeader()->setSectionResizeMode(1, QHeaderView::ResizeToContents);
    historyTable->horizontalHeader()->setSectionResizeMode(2, QHeaderView::ResizeToContents);
    historyTable->horizontalHeader()->setSectionResizeMode(3, QHeaderView::ResizeToContents);
    historyTable->horizontalHeader()->setSectionResizeMode(4, QHeaderView::Stretch);
    historyTable->horizontalHeader()->setSectionResizeMode(5, QHeaderView::Stretch);
    historyMainLayout->addWidget(historyTable, 2);

    QSplitter *historySplitter = new QSplitter(Qt::Horizontal);
    historyDetectionTable = new QTableWidget();
    historyDetectionTable->setColumnCount(8);
    historyDetectionTable->setHorizontalHeaderLabels({"ID", "类别ID", "类别", "置信度", "X", "Y", "宽", "高"});
    historyDetectionTable->setSelectionBehavior(QAbstractItemView::SelectRows);
    historyDetectionTable->setSelectionMode(QAbstractItemView::SingleSelection);
    historyDetectionTable->setEditTriggers(QAbstractItemView::NoEditTriggers);
    historyDetectionTable->verticalHeader()->setVisible(false);
    historyDetectionTable->horizontalHeader()->setStretchLastSection(true);
    historyDetectionTable->horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);

    historyDetail = new QTextEdit();
    historyDetail->setReadOnly(true);
    historyDetail->setStyleSheet("background-color: #F8FAFC; color: #303133; border: 1px solid #DCDFE6; border-radius: 4px;");

    historySplitter->addWidget(historyDetectionTable);
    historySplitter->addWidget(historyDetail);
    historySplitter->setStretchFactor(0, 3);
    historySplitter->setStretchFactor(1, 2);
    historyMainLayout->addWidget(historySplitter, 2);

    mainTabWidget->addTab(tabHistory, "📊 历史记录查询");

    // ==========================================
    // 4. 初始化进程与绑定信号槽
    // ==========================================
    quantProcess = new QProcess(this);
    inferProcess = new QProcess(this);

    connect(btnSelectQuantWeights, &QPushButton::clicked, this, &MainWindow::selectQuantWeights);
    connect(btnSelectQuantData, &QPushButton::clicked, this, &MainWindow::selectQuantDataset);
    connect(btnSelectInferModel, &QPushButton::clicked, this, &MainWindow::selectInferModel);
    connect(btnSelectInferImg, &QPushButton::clicked, this, &MainWindow::selectInferImage);
    connect(btnQuantize, &QPushButton::clicked, this, &MainWindow::startQuantization);
    connect(btnInfer, &QPushButton::clicked, this, &MainWindow::runInference);
    connect(btnRefreshHistory, &QPushButton::clicked, this, &MainWindow::refreshHistory);
    connect(historyTable, &QTableWidget::cellClicked, this, &MainWindow::loadHistoryDetections);

    connect(quantProcess, &QProcess::readyReadStandardOutput, this, &MainWindow::readQuantOutput);
    connect(inferProcess, &QProcess::readyReadStandardOutput, this, &MainWindow::readInferOutput);
    connect(quantProcess, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished),
            this, &MainWindow::quantizationFinished);
    connect(inferProcess, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished),
            this, &MainWindow::inferenceFinished);

    // 错误流绑定（可以复用之前的，或者简单点直接读取并显示）
    connect(quantProcess, &QProcess::readyReadStandardError, [this]() {
        QString err = QString::fromUtf8(quantProcess->readAllStandardError());
        quantLog->append("<font color=\"#67C23A\">" + err.toHtmlEscaped() + "</font>");
    });
    connect(inferProcess, &QProcess::readyReadStandardError, [this]() {
        QString err = QString::fromUtf8(inferProcess->readAllStandardError());
        inferLog->append("<font color=\"#67C23A\">" + err.toHtmlEscaped() + "</font>");
    });
}

void MainWindow::initializeDatabase()
{
    // 程序启动时统一初始化 SQLite，并把同一个连接状态同步到训练、量化、推理日志区。
    const QString databasePath = QDir(appDir()).filePath("cloth_detection.db");
    if (databaseManager.initialize(databasePath)) {
        textLog->append(">> 数据库已连接: " + databasePath);
        quantLog->append(">> 数据库已连接: " + databasePath);
        inferLog->append(">> 数据库已连接: " + databasePath);
        refreshHistory();
    } else {
        const QString message = "数据库初始化失败: " + databaseManager.lastError();
        textLog->append("<font color=\"#F56C6C\">>> " + message.toHtmlEscaped() + "</font>");
        quantLog->append("<font color=\"#F56C6C\">>> " + message.toHtmlEscaped() + "</font>");
        inferLog->append("<font color=\"#F56C6C\">>> " + message.toHtmlEscaped() + "</font>");
    }
}

QString MainWindow::appDir() const
{
    return QCoreApplication::applicationDirPath();
}

QString MainWindow::scriptPath(const QString &scriptName) const
{
    return QDir(appDir()).filePath(scriptName);
}

QString MainWindow::pythonPath() const
{
    const QString fromEnv = QProcessEnvironment::systemEnvironment().value("PYTHON_EXECUTABLE");
    if (!fromEnv.isEmpty()) {
        return fromEnv;
    }

    const QString anacondaPython = "D:/anaconda3/envs/python_3_8/python.exe";
    if (QFileInfo::exists(anacondaPython)) {
        return anacondaPython;
    }

    return "python";
}

QString MainWindow::defaultWeightsPath() const
{
    // 优先使用当前构建目录下最近训练出的 best.pt；同时兼容几个常见 Qt 构建目录，方便切换 Debug Kit 后继续推理。
    const QStringList candidates = {
        QDir(appDir()).filePath("runs/train/clothes_det4/weights/best.pt"),
        QDir(appDir()).filePath("runs/train/clothes_det/weights/best.pt"),
        QDir(appDir()).filePath("runs/train/clothes_det2/weights/best.pt"),
        QDir(appDir()).filePath("runs/train/clothes_det3/weights/best.pt"),
        QDir(appDir()).filePath("../Desktop_Qt_6_11_0_MinGW_64_bit-Debug/runs/train/clothes_det4/weights/best.pt"),
        QDir(appDir()).filePath("../Desktop_Qt_6_11_0_MinGW_64_bit-Debug/runs/train/clothes_det2/weights/best.pt"),
        QDir(appDir()).filePath("../Desktop_Qt_6_11_0_MinGW_64_bit-Debug/runs/train/clothes_det3/weights/best.pt"),
        QDir(appDir()).filePath("../Desktop_Qt_6_11_0_llvm_mingw_64_bit-Debug/runs/train/clothes_det4/weights/best.pt"),
        QDir(appDir()).filePath("../Desktop_Qt_6_11_0_llvm_mingw_64_bit-Debug/runs/train/clothes_det2/weights/best.pt"),
        QDir(appDir()).filePath("../Desktop_Qt_6_11_0_llvm_mingw_64_bit-Debug/runs/train/clothes_det3/weights/best.pt")
    };

    for (const QString &candidate : candidates) {
        if (QFileInfo::exists(candidate)) {
            return candidate;
        }
    }

    return candidates.first();
}

QString MainWindow::quantizedWeightsPath() const
{
    // 量化完成后优先复用本次导出的 ONNX；没有本次结果时再从历史训练目录中寻找可用模型。
    if (!currentQuantizedModelPath.isEmpty() && QFileInfo::exists(currentQuantizedModelPath)) {
        return currentQuantizedModelPath;
    }

    const QStringList candidates = {
        QDir(appDir()).filePath("runs/train/clothes_det4/weights/best_int8.onnx"),
        QDir(appDir()).filePath("runs/train/clothes_det/weights/best_int8.onnx"),
        QDir(appDir()).filePath("runs/train/clothes_det2/weights/best_int8.onnx"),
        QDir(appDir()).filePath("runs/train/clothes_det3/weights/best_int8.onnx"),
        QDir(appDir()).filePath("runs/train/clothes_det4/weights/best.onnx"),
        QDir(appDir()).filePath("runs/train/clothes_det/weights/best.onnx"),
        QDir(appDir()).filePath("runs/train/clothes_det2/weights/best.onnx"),
        QDir(appDir()).filePath("runs/train/clothes_det3/weights/best.onnx"),
        QDir(appDir()).filePath("../Desktop_Qt_6_11_0_MinGW_64_bit-Debug/runs/train/clothes_det4/weights/best.onnx"),
        QDir(appDir()).filePath("../Desktop_Qt_6_11_0_MinGW_64_bit-Debug/runs/train/clothes_det2/weights/best.onnx"),
        QDir(appDir()).filePath("../Desktop_Qt_6_11_0_MinGW_64_bit-Debug/runs/train/clothes_det4/weights/best_int8.onnx"),
        QDir(appDir()).filePath("../Desktop_Qt_6_11_0_MinGW_64_bit-Debug/runs/train/clothes_det2/weights/best_int8.onnx"),
        QDir(appDir()).filePath("../Desktop_Qt_6_11_0_llvm_mingw_64_bit-Debug/runs/train/clothes_det4/weights/best.onnx"),
        QDir(appDir()).filePath("../Desktop_Qt_6_11_0_llvm_mingw_64_bit-Debug/runs/train/clothes_det2/weights/best.onnx"),
        QDir(appDir()).filePath("../Desktop_Qt_6_11_0_llvm_mingw_64_bit-Debug/runs/train/clothes_det4/weights/best_int8.onnx"),
        QDir(appDir()).filePath("../Desktop_Qt_6_11_0_llvm_mingw_64_bit-Debug/runs/train/clothes_det2/weights/best_int8.onnx")
    };

    for (const QString &candidate : candidates) {
        if (QFileInfo::exists(candidate)) {
            return candidate;
        }
    }

    return defaultWeightsPath();
}

QString MainWindow::cleanProcessText(const QByteArray &data) const
{
    QString text = QString::fromUtf8(data);
    QRegularExpression ansiRegex("\\x1B\\[[0-9;]*[a-zA-Z]");
    text.remove(ansiRegex);
    return text;
}

bool MainWindow::startPython(QProcess *process,
                             const QString &scriptName,
                             const QStringList &arguments,
                             QTextEdit *log)
{
    // 所有 Python 脚本都从这里启动，统一设置 -u、工作目录和启动失败提示，避免训练/量化/推理各自重复处理。
    const QString fullScriptPath = scriptPath(scriptName);
    if (!QFileInfo::exists(fullScriptPath)) {
        log->append("<font color=\"#F56C6C\">>> 找不到脚本: " + fullScriptPath.toHtmlEscaped() + "</font>");
        return false;
    }

    QStringList fullArguments;
    fullArguments << "-u" << fullScriptPath;
    fullArguments << arguments;

    process->setWorkingDirectory(appDir());
    process->start(pythonPath(), fullArguments);

    if (!process->waitForStarted(3000)) {
        log->append("<font color=\"#F56C6C\">>> Python 启动失败: " + process->errorString().toHtmlEscaped() + "</font>");
        return false;
    }

    return true;
}

QTableWidgetItem *MainWindow::readOnlyItem(const QString &text) const
{
    QTableWidgetItem *item = new QTableWidgetItem(text);
    item->setFlags(item->flags() & ~Qt::ItemIsEditable);
    return item;
}

QString MainWindow::trainingDataYamlPath() const
{
    // 用户可以直接选择 data.yaml，也可以选择 train/val 图片目录；后者会自动生成 YOLO 需要的 YAML。
    QString generatedPath;
    QString errorMessage;
    if (!editTrainImagesPath->text().trimmed().isEmpty()
        || !editValImagesPath->text().trimmed().isEmpty()) {
        if (writeGeneratedTrainingYaml(&generatedPath, &errorMessage)) {
            return generatedPath;
        }
        return QString();
    }

    return editDataPath->text().remove("\"").trimmed();
}

bool MainWindow::writeGeneratedTrainingYaml(QString *yamlPath, QString *errorMessage) const
{
    // 根据界面上的训练集/验证集目录生成临时 data.yaml，让用户不必手写 YOLO 数据集配置。
    const QString trainDir = editTrainImagesPath->text().remove("\"").trimmed();
    const QString valDir = editValImagesPath->text().remove("\"").trimmed();

    if (trainDir.isEmpty() || valDir.isEmpty()) {
        if (errorMessage) {
            *errorMessage = "请同时选择训练集图片目录和验证集图片目录。";
        }
        return false;
    }

    if (!QDir(trainDir).exists() || !QDir(valDir).exists()) {
        if (errorMessage) {
            *errorMessage = "训练集或验证集图片目录不存在。";
        }
        return false;
    }

    QDir outputDir(QDir(appDir()).filePath("generated_datasets"));
    if (!outputDir.exists() && !QDir().mkpath(outputDir.absolutePath())) {
        if (errorMessage) {
            *errorMessage = "无法创建 generated_datasets 目录。";
        }
        return false;
    }

    const QString fileName = "training_" + QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss") + ".yaml";
    const QString fullPath = outputDir.filePath(fileName);
    QFile file(fullPath);
    if (!file.open(QIODevice::WriteOnly | QIODevice::Text)) {
        if (errorMessage) {
            *errorMessage = "无法写入 data.yaml: " + file.errorString();
        }
        return false;
    }

    QTextStream out(&file);
    QString trainPathForYaml = trainDir;
    QString valPathForYaml = valDir;
    trainPathForYaml.replace("\\", "/");
    valPathForYaml.replace("\\", "/");
    out << "path: /\n";
    out << "train: \"" << trainPathForYaml << "\"\n";
    out << "val: \"" << valPathForYaml << "\"\n";
    out << "names:\n";
    for (int i = 0; i < classNames.size(); ++i) {
        out << "  " << i << ": " << classNames[i] << "\n";
    }
    file.close();

    if (yamlPath) {
        *yamlPath = fullPath;
    }
    return true;
}

bool MainWindow::parseTrainingMetrics(const QString &csvPath,
                                      double *precision,
                                      double *recall,
                                      double *map50,
                                      double *map5095) const
{
    // 读取 results.csv 的最后一行，作为本次训练最终性能指标写入摘要和数据库。
    QFile file(csvPath);
    if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) {
        return false;
    }

    QStringList lines;
    QTextStream in(&file);
    while (!in.atEnd()) {
        const QString line = in.readLine().trimmed();
        if (!line.isEmpty()) {
            lines.append(line);
        }
    }

    if (lines.size() < 2) {
        return false;
    }

    const QStringList headers = lines.first().split(',', Qt::KeepEmptyParts);
    const QStringList values = lines.last().split(',', Qt::KeepEmptyParts);
    auto valueFor = [&](const QStringList &needles, double *target) {
        if (!target) {
            return;
        }
        *target = -1.0;
        for (int i = 0; i < headers.size() && i < values.size(); ++i) {
            const QString header = headers[i].trimmed();
            bool matched = true;
            for (const QString &needle : needles) {
                if (!header.contains(needle, Qt::CaseInsensitive)) {
                    matched = false;
                    break;
                }
            }
            if (matched) {
                bool ok = false;
                const double parsed = values[i].trimmed().toDouble(&ok);
                if (ok) {
                    *target = parsed;
                }
                return;
            }
        }
    };

    valueFor({"precision"}, precision);
    valueFor({"recall"}, recall);
    valueFor({"mAP50"}, map50);
    valueFor({"mAP50-95"}, map5095);
    return true;
}

bool MainWindow::parseTrainingMetricHistory(const QString &csvPath,
                                            QVector<double> *epochs,
                                            QVector<double> *precision,
                                            QVector<double> *recall,
                                            QVector<double> *map50,
                                            QVector<double> *map5095) const
{
    // 读取完整 results.csv 曲线数据，用于在界面上绘制训练过程中的 Precision/Recall/mAP 变化。
    if (epochs) epochs->clear();
    if (precision) precision->clear();
    if (recall) recall->clear();
    if (map50) map50->clear();
    if (map5095) map5095->clear();

    QFile file(csvPath);
    if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) {
        return false;
    }

    QStringList lines;
    QTextStream in(&file);
    while (!in.atEnd()) {
        const QString line = in.readLine().trimmed();
        if (!line.isEmpty()) {
            lines.append(line);
        }
    }
    if (lines.size() < 2) {
        return false;
    }

    const QStringList headers = lines.first().split(',', Qt::KeepEmptyParts);
    auto indexFor = [&](const QStringList &needles, const QStringList &excludes = {}) {
        for (int i = 0; i < headers.size(); ++i) {
            const QString header = headers[i].trimmed();
            bool matched = true;
            for (const QString &needle : needles) {
                if (!header.contains(needle, Qt::CaseInsensitive)) {
                    matched = false;
                    break;
                }
            }
            for (const QString &exclude : excludes) {
                if (header.contains(exclude, Qt::CaseInsensitive)) {
                    matched = false;
                    break;
                }
            }
            if (matched) {
                return i;
            }
        }
        return -1;
    };

    const int epochIndex = indexFor({"epoch"});
    const int precisionIndex = indexFor({"precision"});
    const int recallIndex = indexFor({"recall"});
    const int map50Index = indexFor({"mAP50"}, {"95"});
    const int map5095Index = indexFor({"mAP50-95"});
    if (precisionIndex < 0 && recallIndex < 0 && map50Index < 0 && map5095Index < 0) {
        return false;
    }

    auto appendMetric = [](const QStringList &values, int index, QVector<double> *target) {
        if (!target || index < 0 || index >= values.size()) {
            return;
        }
        bool ok = false;
        const double value = values[index].trimmed().toDouble(&ok);
        target->append(ok ? value : -1.0);
    };

    for (int row = 1; row < lines.size(); ++row) {
        const QStringList values = lines[row].split(',', Qt::KeepEmptyParts);
        bool ok = false;
        double epoch = epochIndex >= 0 && epochIndex < values.size()
                           ? values[epochIndex].trimmed().toDouble(&ok)
                           : row;
        if (!ok) {
            epoch = row;
        }
        if (epochs) epochs->append(epoch);
        appendMetric(values, precisionIndex, precision);
        appendMetric(values, recallIndex, recall);
        appendMetric(values, map50Index, map50);
        appendMetric(values, map5095Index, map5095);
    }

    return epochs && !epochs->isEmpty();
}

void MainWindow::updateTrainingSummary(double precision, double recall, double map50, double map5095)
{
    auto metricText = [](double value) {
        return value >= 0.0 ? QString::number(value, 'f', 4) : QString("未解析到");
    };

    trainingSummary->setPlainText(
        "模型文件:\n" + currentTrainingModelPath + "\n\n"
        "性能指标文件:\n" + currentTrainingMetricsPath + "\n\n"
        "训练输出目录:\n" + currentTrainingRunDir + "\n\n"
        "结果图:\n" + currentTrainingResultsImagePath + "\n"
        "参数文件:\n" + currentTrainingArgsPath + "\n\n"
        "Precision: " + metricText(precision) + "\n"
        "Recall: " + metricText(recall) + "\n"
        "mAP50: " + metricText(map50) + "\n"
        "mAP50-95: " + metricText(map5095)
    );
}

void MainWindow::updateTrainingProgressSummary(const QString &stage, const QString &detail)
{
    // 把训练脚本输出的阶段、Epoch 和耗时压缩成一块实时摘要，避免用户只能盯着长日志判断进度。
    const int percent = currentTrainingTotalEpochs > 0
                            ? qBound(0,
                                     static_cast<int>((currentTrainingCurrentEpoch * 100.0) / currentTrainingTotalEpochs),
                                     100)
                            : 0;
    if (trainingProgressBar) {
        trainingProgressBar->setValue(percent);
        if (currentTrainingTotalEpochs > 0) {
            trainingProgressBar->setFormat(QString("%1%  Epoch %2/%3")
                                               .arg(percent)
                                               .arg(currentTrainingCurrentEpoch)
                                               .arg(currentTrainingTotalEpochs));
        } else {
            trainingProgressBar->setFormat(stage);
        }
    }

    QString elapsedText = "未开始";
    if (currentTrainingStartedAt.isValid()) {
        const qint64 seconds = currentTrainingStartedAt.secsTo(QDateTime::currentDateTime());
        elapsedText = QString("%1:%2")
                          .arg(seconds / 60, 2, 10, QChar('0'))
                          .arg(seconds % 60, 2, 10, QChar('0'));
    }

    QStringList lines;
    lines << "状态: " + stage;
    if (currentTrainingTotalEpochs > 0) {
        lines << QString("进度: Epoch %1 / %2 (%3%)")
                     .arg(currentTrainingCurrentEpoch)
                     .arg(currentTrainingTotalEpochs)
                     .arg(percent);
    } else {
        lines << "进度: 等待训练日志...";
    }
    lines << "已用时: " + elapsedText;
    if (!currentTrainingDataPath.isEmpty()) {
        lines << "数据集: " + currentTrainingDataPath;
    }
    if (!currentTrainingBaseModel.isEmpty()) {
        lines << "基础模型: " + currentTrainingBaseModel;
    }
    if (!currentTrainingDevice.isEmpty()) {
        lines << "设备: " + currentTrainingDevice;
    }
    const QString latest = !detail.isEmpty() ? detail : currentTrainingLatestLine;
    if (!latest.isEmpty()) {
        lines << "最新输出: " + latest;
    }

    trainingSummary->setPlainText(lines.join('\n'));
}

bool MainWindow::updateTrainingProgressFromLine(const QString &line)
{
    // 解析 YOLO 训练日志：识别 “当前 epoch/总 epoch”、启动、扫描、完成等关键行并刷新进度条。
    QString cleaned = line.trimmed();
    if (cleaned.isEmpty() || cleaned.startsWith("QT_")) {
        return false;
    }

    currentTrainingLatestLine = cleaned;

    QRegularExpression epochRegex("^\\s*(\\d+)\\s*/\\s*(\\d+)\\b");
    QRegularExpressionMatch epochMatch = epochRegex.match(cleaned);
    if (epochMatch.hasMatch()) {
        currentTrainingCurrentEpoch = epochMatch.captured(1).toInt();
        currentTrainingTotalEpochs = epochMatch.captured(2).toInt();
        updateTrainingProgressSummary("训练进行中", cleaned);
        return true;
    }

    QRegularExpression pythonEpochsRegex("Epochs:\\s*(\\d+)");
    QRegularExpressionMatch totalMatch = pythonEpochsRegex.match(cleaned);
    if (totalMatch.hasMatch()) {
        currentTrainingTotalEpochs = totalMatch.captured(1).toInt();
        updateTrainingProgressSummary("训练配置已读取", cleaned);
        return true;
    }

    if (cleaned.contains("训练完成") || cleaned.contains("Training complete", Qt::CaseInsensitive)) {
        if (currentTrainingTotalEpochs > 0) {
            currentTrainingCurrentEpoch = currentTrainingTotalEpochs;
        }
        updateTrainingProgressSummary("训练完成", cleaned);
        return true;
    }

    if (cleaned.contains("Epoch") || cleaned.contains("Scanning") || cleaned.contains("Starting")
        || cleaned.contains("optimizer") || cleaned.contains("模型") || cleaned.contains("数据集")) {
        updateTrainingProgressSummary("训练进行中", cleaned);
        return true;
    }

    updateTrainingProgressSummary("训练进行中", cleaned);
    return true;
}

void MainWindow::resetTrainingMetricsVisualization(const QString &message)
{
    // 训练开始或解析失败时清空指标图，给用户明确的当前状态。
    if (trainingMetricsTable) {
        for (int column = 0; column < trainingMetricsTable->columnCount(); ++column) {
            trainingMetricsTable->setItem(0, column, readOnlyItem("--"));
        }
    }

    if (!trainingMetricsScene) {
        return;
    }
    trainingMetricsScene->clear();
    trainingMetricsScene->setSceneRect(0, 0, 760, 220);
    QGraphicsTextItem *textItem = trainingMetricsScene->addText(message);
    textItem->setDefaultTextColor(QColor("#606266"));
    textItem->setPos(22, 90);
}

void MainWindow::updateTrainingMetricsVisualization(const QString &csvPath)
{
    // 这里不用额外引入 QtCharts，直接用 QGraphicsScene 绘制轻量级指标曲线，降低项目依赖复杂度。
    QVector<double> epochs;
    QVector<double> precisionValues;
    QVector<double> recallValues;
    QVector<double> map50Values;
    QVector<double> map5095Values;
    if (!parseTrainingMetricHistory(csvPath,
                                    &epochs,
                                    &precisionValues,
                                    &recallValues,
                                    &map50Values,
                                    &map5095Values)) {
        resetTrainingMetricsVisualization("未能从 results.csv 解析可视化指标。");
        return;
    }

    auto lastValid = [](const QVector<double> &values) {
        for (int i = values.size() - 1; i >= 0; --i) {
            if (values[i] >= 0.0) {
                return values[i];
            }
        }
        return -1.0;
    };
    auto metricItem = [&](const QVector<double> &values) {
        const double value = lastValid(values);
        return readOnlyItem(value >= 0.0 ? QString::number(value, 'f', 4) : QString("--"));
    };

    trainingMetricsTable->setItem(0, 0, metricItem(precisionValues));
    trainingMetricsTable->setItem(0, 1, metricItem(recallValues));
    trainingMetricsTable->setItem(0, 2, metricItem(map50Values));
    trainingMetricsTable->setItem(0, 3, metricItem(map5095Values));

    trainingMetricsScene->clear();
    const qreal width = 760;
    const qreal height = 240;
    const qreal left = 58;
    const qreal right = 18;
    const qreal top = 22;
    const qreal bottom = 42;
    const qreal plotW = width - left - right;
    const qreal plotH = height - top - bottom;
    trainingMetricsScene->setSceneRect(0, 0, width, height);

    const QColor axisColor("#909399");
    const QColor gridColor("#E4E7ED");
    trainingMetricsScene->addRect(left, top, plotW, plotH, QPen(axisColor), QBrush(Qt::NoBrush));
    for (int i = 0; i <= 4; ++i) {
        const qreal y = top + plotH * i / 4.0;
        trainingMetricsScene->addLine(left, y, left + plotW, y, QPen(gridColor));
        QGraphicsTextItem *label = trainingMetricsScene->addText(QString::number(1.0 - i * 0.25, 'f', 2));
        label->setDefaultTextColor(QColor("#606266"));
        label->setPos(12, y - 10);
    }

    const int count = epochs.size();
    auto pointFor = [&](int index, double value) {
        const qreal x = count > 1 ? left + plotW * index / (count - 1) : left + plotW / 2.0;
        const double clamped = std::clamp(value, 0.0, 1.0);
        const qreal y = top + plotH * (1.0 - clamped);
        return QPointF(x, y);
    };

    auto drawSeries = [&](const QVector<double> &values, const QColor &color, const QString &name, int legendIndex) {
        QPointF previous;
        bool hasPrevious = false;
        const int n = qMin(count, values.size());
        for (int i = 0; i < n; ++i) {
            if (values[i] < 0.0) {
                hasPrevious = false;
                continue;
            }
            const QPointF current = pointFor(i, values[i]);
            if (hasPrevious) {
                trainingMetricsScene->addLine(QLineF(previous, current), QPen(color, 2.2));
            }
            trainingMetricsScene->addEllipse(current.x() - 2.3, current.y() - 2.3, 4.6, 4.6,
                                             QPen(color), QBrush(color));
            previous = current;
            hasPrevious = true;
        }

        const qreal legendX = left + legendIndex * 150;
        const qreal legendY = height - 28;
        trainingMetricsScene->addLine(legendX, legendY + 8, legendX + 22, legendY + 8, QPen(color, 3));
        QGraphicsTextItem *label = trainingMetricsScene->addText(name);
        label->setDefaultTextColor(QColor("#303133"));
        label->setPos(legendX + 28, legendY);
    };

    drawSeries(precisionValues, QColor("#409EFF"), "Precision", 0);
    drawSeries(recallValues, QColor("#67C23A"), "Recall", 1);
    drawSeries(map50Values, QColor("#E6A23C"), "mAP50", 2);
    drawSeries(map5095Values, QColor("#F56C6C"), "mAP50-95", 3);

    QGraphicsTextItem *xStart = trainingMetricsScene->addText(QString("Epoch %1").arg(epochs.first(), 0, 'f', 0));
    xStart->setDefaultTextColor(QColor("#606266"));
    xStart->setPos(left, top + plotH + 6);
    QGraphicsTextItem *xEnd = trainingMetricsScene->addText(QString("Epoch %1").arg(epochs.last(), 0, 'f', 0));
    xEnd->setDefaultTextColor(QColor("#606266"));
    xEnd->setPos(left + plotW - 70, top + plotH + 6);

    trainingMetricsView->fitInView(trainingMetricsScene->sceneRect(), Qt::KeepAspectRatio);
}

QString MainWindow::inferenceImageFilter() const
{
    return "图像文件 (*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff);;所有文件 (*.*)";
}

void MainWindow::appendInferenceDetection(int classId,
                                          const QString &className,
                                          double confidence,
                                          double x,
                                          double y,
                                          double width,
                                          double height)
{
    const int row = inferResultTable->rowCount();
    inferResultTable->insertRow(row);
    inferResultTable->setItem(row, 0, readOnlyItem(QString::number(classId)));
    inferResultTable->setItem(row, 1, readOnlyItem(className));
    inferResultTable->setItem(row, 2, readOnlyItem(QString::number(confidence, 'f', 2)));
    inferResultTable->setItem(row, 3, readOnlyItem(QString::number(x, 'f', 1)));
    inferResultTable->setItem(row, 4, readOnlyItem(QString::number(y, 'f', 1)));
    inferResultTable->setItem(row, 5, readOnlyItem(QString::number(width, 'f', 1)));
    inferResultTable->setItem(row, 6, readOnlyItem(QString::number(height, 'f', 1)));
}

bool MainWindow::runCppQuantizedInference()
{
    inferLog->append(">> 已选择 C++ ONNX Runtime 推理。 ");
    if (!currentInferenceModelPath.endsWith(".onnx", Qt::CaseInsensitive)) {
        QMessageBox::warning(this, "提示", "C++ ONNX Runtime 推理需要选择 .onnx 模型。 ");
        inferLog->append("<font color=\"#F56C6C\">>> C++ 推理只支持 ONNX / INT8 ONNX 模型。</font>");
        return false;
    }

    QString errorMessage;
    OnnxDetector detector;
    inferLog->append(">> 正在加载 ONNX 模型: " + currentInferenceModelPath);
    if (!detector.loadModel(currentInferenceModelPath, &errorMessage)) {
        inferLog->append("<font color=\"#F56C6C\">>> " + errorMessage.toHtmlEscaped() + "</font>");
        return false;
    }

    inferLog->append(">> 模型加载成功，开始执行 C++ 推理...");
    QList<DetectionResult> detections = detector.infer(inferImgPath,
                                                       classNames,
                                                       static_cast<float>(spinInferConf->value()),
                                                       &errorMessage);
    if (!errorMessage.isEmpty()) {
        inferLog->append("<font color=\"#F56C6C\">>> " + errorMessage.toHtmlEscaped() + "</font>");
        return false;
    }

    for (const DetectionResult &det : detections) {
        const QRectF box = det.box;
        QGraphicsRectItem *rectItem = inferScene->addRect(box, QPen(QColor("#F56C6C"), 3));
        rectItem->setZValue(1);

        const QString labelText = det.className + " " + QString::number(det.confidence, 'f', 2);
        QGraphicsTextItem *textItem = inferScene->addText(labelText);
        textItem->setDefaultTextColor(Qt::white);
        QGraphicsRectItem *bgItem = inferScene->addRect(textItem->boundingRect(),
                                                        Qt::NoPen,
                                                        QBrush(QColor(0, 0, 0, 150)));
        const qreal labelX = box.x();
        const qreal labelY = qMax<qreal>(0.0, box.y() - 25.0);
        bgItem->setPos(labelX, labelY);
        textItem->setPos(labelX, labelY);
        bgItem->setZValue(2);
        textItem->setZValue(3);

        appendInferenceDetection(det.classId,
                                 det.className,
                                 det.confidence,
                                 box.x(),
                                 box.y(),
                                 box.width(),
                                 box.height());

        if (!databaseManager.addDetection(currentInferenceRunId,
                                          det.classId,
                                          det.className,
                                          det.confidence,
                                          box.x(),
                                          box.y(),
                                          box.width(),
                                          box.height())) {
            inferLog->append("<font color=\"#E6A23C\">>> 检测结果入库失败: "
                             + databaseManager.lastError().toHtmlEscaped()
                             + "</font>");
        }
    }

    inferLog->append(QString(">> C++ ONNX Runtime 推理完成，共检测到 %1 个目标。 ").arg(detections.size()));
    return true;
}

QGraphicsView *MainWindow::activeGraphicsView() const
{
    if (!mainTabWidget) {
        return nullptr;
    }

    QWidget *current = mainTabWidget->currentWidget();
    if (current == tabInference) {
        return inferView;
    }

    return graphicsView;
}

QStringList MainWindow::collectImageFiles(const QString &dirPath) const
{
    QDir dir(dirPath);
    const QStringList filters = {"*.png", "*.jpg", "*.jpeg", "*.bmp", "*.webp", "*.tif", "*.tiff"};
    QFileInfoList entries = dir.entryInfoList(filters, QDir::Files, QDir::Name);
    QStringList files;
    for (const QFileInfo &info : entries) {
        files.append(info.absoluteFilePath());
    }
    return files;
}

bool MainWindow::loadImageFile(const QString &fileName, bool loadExistingLabels)
{
    // 加载一张图片时重置画布、标注列表和表格；需要时同步读取同名 YOLO 标签文件。
    QPixmap image(fileName);
    if (image.isNull()) {
        QMessageBox::warning(this, "图片读取失败", "无法打开图片：\n" + fileName);
        return false;
    }

    currentImgPath = fileName;
    currentImgWidth = image.width();
    currentImgHeight = image.height();

    rectList.clear();
    annotationItems.clear();
    annotationTextItems.clear();
    labelList->clear();
    if (annotationTable) {
        annotationTable->setRowCount(0);
    }

    scene->clear();
    scene->addPixmap(image);
    graphicsView->fitInView(scene->itemsBoundingRect(), Qt::KeepAspectRatio);

    if (loadExistingLabels) {
        loadLabelsForCurrentImage();
    }

    refreshAnnotationTable();
    updateImageNavigationStatus();
    statusBar()->showMessage("已打开图片：" + fileName);
    return true;
}

bool MainWindow::loadDatasetImage(int index)
{
    if (index < 0 || index >= datasetImages.size()) {
        return false;
    }

    if (!autoSaveCurrentLabels()) {
        return false;
    }

    currentImageIndex = index;
    if (imageList && imageList->currentRow() != index) {
        const QSignalBlocker blocker(imageList);
        imageList->setCurrentRow(index);
    }

    return loadImageFile(datasetImages[index], true);
}

bool MainWindow::autoSaveCurrentLabels()
{
    if (currentImgPath.isEmpty()) {
        return true;
    }

    QFileInfo imgInfo(currentImgPath);
    const QString txtPath = imgInfo.absolutePath() + "/" + imgInfo.completeBaseName() + ".txt";
    return saveLabelsToPath(txtPath, false);
}

bool MainWindow::saveLabelsToPath(const QString &txtPath, bool showMessage)
{
    // 将画布上的像素坐标转换成 YOLO 标准格式：class cx cy w h，四个坐标都归一化到 0~1。
    if (currentImgPath.isEmpty()) {
        if (showMessage) {
            QMessageBox::warning(this, "提示", "请先打开图片。");
        }
        return false;
    }

    QFile file(txtPath);
    if (!file.open(QIODevice::WriteOnly | QIODevice::Text)) {
        if (showMessage) {
            QMessageBox::warning(this, "保存失败", "无法写入标签文件：\n" + txtPath + "\n" + file.errorString());
        }
        return false;
    }

    QTextStream out(&file);
    for (int i = 0; i < annotationItems.size(); ++i) {
        const QString label = labelList->item(i) ? labelList->item(i)->text() : QString();
        const int classId = qMax(0, classNames.indexOf(label));
        QRectF r = currentAnnotationRect(i).intersected(QRectF(0, 0, currentImgWidth, currentImgHeight));
        if (r.width() <= 0 || r.height() <= 0 || currentImgWidth <= 0 || currentImgHeight <= 0) {
            continue;
        }
        out << classId << " "
            << (r.x() + r.width() / 2.0) / currentImgWidth << " "
            << (r.y() + r.height() / 2.0) / currentImgHeight << " "
            << r.width() / currentImgWidth << " "
            << r.height() / currentImgHeight << "\n";
    }
    file.close();

    if (showMessage) {
        QMessageBox::information(this, "保存成功", "标签已保存：\n" + txtPath);
    }
    return true;
}

bool MainWindow::loadLabelsForCurrentImage()
{
    // 读取与图片同名的 .txt 标签文件，并把 YOLO 归一化坐标还原成可拖拽的 QGraphicsRectItem。
    if (currentImgPath.isEmpty() || currentImgWidth <= 0 || currentImgHeight <= 0) {
        return false;
    }

    QFileInfo imgInfo(currentImgPath);
    const QString txtPath = imgInfo.absolutePath() + "/" + imgInfo.completeBaseName() + ".txt";
    QFile file(txtPath);
    if (!file.exists()) {
        return false;
    }
    if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) {
        statusBar()->showMessage("标签文件存在但无法读取：" + txtPath);
        return false;
    }

    QTextStream in(&file);
    while (!in.atEnd()) {
        const QString line = in.readLine().trimmed();
        if (line.isEmpty()) {
            continue;
        }
        const QStringList parts = line.split(QRegularExpression("\\s+"), Qt::SkipEmptyParts);
        if (parts.size() < 5) {
            continue;
        }
        bool okClass = false, okX = false, okY = false, okW = false, okH = false;
        const int classId = parts[0].toInt(&okClass);
        const double cx = parts[1].toDouble(&okX) * currentImgWidth;
        const double cy = parts[2].toDouble(&okY) * currentImgHeight;
        const double w = parts[3].toDouble(&okW) * currentImgWidth;
        const double h = parts[4].toDouble(&okH) * currentImgHeight;
        if (!okClass || !okX || !okY || !okW || !okH || w <= 0 || h <= 0) {
            continue;
        }

        const QString label = classNames.value(classId, QString("class_%1").arg(classId));
        if (!classNames.contains(label)) {
            classNames.append(label);
        }
        QRectF rect(cx - w / 2.0, cy - h / 2.0, w, h);
        rect = rect.intersected(QRectF(0, 0, currentImgWidth, currentImgHeight));
        if (rect.width() <= 1 || rect.height() <= 1) {
            continue;
        }

        QGraphicsRectItem *rectItem = scene->addRect(rect, QPen(Qt::red, 2));
        rectItem->setFlag(QGraphicsItem::ItemIsSelectable, true);
        rectItem->setFlag(QGraphicsItem::ItemIsMovable, true);
        rectItem->setData(0, annotationItems.size());
        annotationItems.append(rectItem);
        rectList.append(rect);
        labelList->addItem(label);

        QGraphicsTextItem *text = scene->addText(label);
        text->setDefaultTextColor(QColor("#F56C6C"));
        text->setParentItem(rectItem);
        text->setAcceptedMouseButtons(Qt::NoButton);
        text->setPos(rect.topLeft());
        annotationTextItems.append(text);
    }

    return true;
}

void MainWindow::refreshAnnotationTable()
{
    if (!annotationTable) {
        return;
    }

    const QSignalBlocker blocker(annotationTable);
    annotationTable->setRowCount(annotationItems.size());
    for (int i = 0; i < annotationItems.size(); ++i) {
        const QRectF r = currentAnnotationRect(i);
        const QString label = labelList->item(i) ? labelList->item(i)->text() : QString();
        annotationTable->setItem(i, 0, readOnlyItem(label));
        annotationTable->setItem(i, 1, readOnlyItem(QString::number(r.x(), 'f', 1)));
        annotationTable->setItem(i, 2, readOnlyItem(QString::number(r.y(), 'f', 1)));
        annotationTable->setItem(i, 3, readOnlyItem(QString::number(r.width(), 'f', 1)));
        annotationTable->setItem(i, 4, readOnlyItem(QString::number(r.height(), 'f', 1)));
        annotationTable->setItem(i, 5, readOnlyItem(QString::number(i)));
    }
    syncCurrentGeometryControls();
    updateAnnotationStatus();
}

void MainWindow::selectAnnotationRow(int row)
{
    if (suppressAnnotationSelection) {
        return;
    }
    suppressAnnotationSelection = true;

    if (row >= 0 && row < annotationItems.size()) {
        if (labelList && labelList->currentRow() != row) {
            labelList->setCurrentRow(row);
        }
        if (annotationTable && annotationTable->currentRow() != row) {
            annotationTable->selectRow(row);
        }
        scene->clearSelection();
        if (annotationItems[row]) {
            annotationItems[row]->setSelected(true);
        }
    }

    suppressAnnotationSelection = false;
    syncCurrentGeometryControls();
}

void MainWindow::syncCurrentGeometryControls()
{
    const int index = selectedAnnotationIndex();
    const bool enabled = index >= 0;
    for (QDoubleSpinBox *spin : {spinAnnoX, spinAnnoY, spinAnnoW, spinAnnoH}) {
        if (spin) {
            spin->setEnabled(enabled);
        }
    }
    if (btnApplyGeometry) {
        btnApplyGeometry->setEnabled(enabled);
    }
    if (!enabled) {
        return;
    }
    const QRectF r = currentAnnotationRect(index);
    const QSignalBlocker b1(spinAnnoX);
    const QSignalBlocker b2(spinAnnoY);
    const QSignalBlocker b3(spinAnnoW);
    const QSignalBlocker b4(spinAnnoH);
    spinAnnoX->setValue(r.x());
    spinAnnoY->setValue(r.y());
    spinAnnoW->setValue(r.width());
    spinAnnoH->setValue(r.height());
}

void MainWindow::updateImageNavigationStatus()
{
    const bool hasDataset = !datasetImages.isEmpty();
    if (btnPrevImage) {
        btnPrevImage->setEnabled(hasDataset && currentImageIndex > 0);
    }
    if (btnNextImage) {
        btnNextImage->setEnabled(hasDataset && currentImageIndex >= 0 && currentImageIndex < datasetImages.size() - 1);
    }
    if (imageList && currentImageIndex >= 0 && currentImageIndex < imageList->count() && imageList->currentRow() != currentImageIndex) {
        const QSignalBlocker blocker(imageList);
        imageList->setCurrentRow(currentImageIndex);
    }
}

bool MainWindow::loadClassNamesFromYaml(const QString &yamlPath, QStringList *names, QString *errorMessage) const
{
    // 兼容常见 YOLO data.yaml 写法：names: [a,b]、names: {0:a}，以及缩进块列表/映射。
    if (names) {
        names->clear();
    }

    QFile file(yamlPath);
    if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) {
        if (errorMessage) {
            *errorMessage = "无法读取 data.yaml: " + yamlPath;
        }
        return false;
    }

    QStringList lines;
    QTextStream in(&file);
    while (!in.atEnd()) {
        lines.append(in.readLine());
    }

    QStringList parsed;
    bool inNamesBlock = false;
    QRegularExpression mapLine("^\\s*(\\d+)\\s*:\\s*[\\\"']?([^\\\"'#]+)[\\\"']?\\s*(?:#.*)?$");
    QRegularExpression dashLine("^\\s*-\\s*[\\\"']?([^\\\"'#]+)[\\\"']?\\s*(?:#.*)?$");
    QRegularExpression inlineList("names\\s*:\\s*\\[(.*)\\]");
    QRegularExpression inlineMap("names\\s*:\\s*\\{(.*)\\}");

    for (const QString &raw : lines) {
        const QString line = raw.trimmed();
        if (line.isEmpty() || line.startsWith('#')) {
            continue;
        }

        QRegularExpressionMatch listMatch = inlineList.match(line);
        if (listMatch.hasMatch()) {
            const QString body = listMatch.captured(1);
            const QStringList parts = body.split(',', Qt::SkipEmptyParts);
            for (QString part : parts) {
                part = part.trimmed().remove('"').remove('\'');
                if (!part.isEmpty()) parsed.append(part);
            }
            break;
        }

        QRegularExpressionMatch mapMatch = inlineMap.match(line);
        if (mapMatch.hasMatch()) {
            const QString body = mapMatch.captured(1);
            const QStringList parts = body.split(',', Qt::SkipEmptyParts);
            QMap<int, QString> ordered;
            QRegularExpression pairRegex("(\\d+)\\s*:\\s*[\\\"']?([^\\\"']+)[\\\"']?");
            for (const QString &part : parts) {
                QRegularExpressionMatch pm = pairRegex.match(part.trimmed());
                if (pm.hasMatch()) ordered.insert(pm.captured(1).toInt(), pm.captured(2).trimmed());
            }
            for (auto it = ordered.constBegin(); it != ordered.constEnd(); ++it) parsed.append(it.value());
            break;
        }

        if (line == "names:" || line.startsWith("names:")) {
            inNamesBlock = true;
            continue;
        }

        if (inNamesBlock) {
            QRegularExpressionMatch mm = mapLine.match(raw);
            QRegularExpressionMatch dm = dashLine.match(raw);
            if (mm.hasMatch()) {
                const int id = mm.captured(1).toInt();
                QString label = mm.captured(2).trimmed();
                while (parsed.size() <= id) parsed.append(QString());
                parsed[id] = label;
            } else if (dm.hasMatch()) {
                parsed.append(dm.captured(1).trimmed());
            } else if (!raw.startsWith(' ') && !raw.startsWith('\t')) {
                break;
            }
        }
    }

    parsed.removeAll(QString());
    if (parsed.isEmpty()) {
        if (errorMessage) {
            *errorMessage = "data.yaml 中未解析到 names 类别。";
        }
        return false;
    }

    if (names) {
        *names = parsed;
    }
    return true;
}

void MainWindow::applyClassNames(const QStringList &names, const QString &source)
{
    if (names.isEmpty()) {
        return;
    }
    classNames = names;
    updateAnnotationStatus();
    statusBar()->showMessage(QString("已从 %1 加载 %2 个类别").arg(source).arg(classNames.size()));
}


int MainWindow::selectedAnnotationIndex() const
{
    const int tableRow = annotationTable ? annotationTable->currentRow() : -1;
    if (tableRow >= 0 && tableRow < annotationItems.size()) {
        return tableRow;
    }

    const int row = labelList ? labelList->currentRow() : -1;
    if (row >= 0 && row < annotationItems.size()) {
        return row;
    }

    if (!scene) {
        return -1;
    }

    const QList<QGraphicsItem *> selectedItems = scene->selectedItems();
    for (QGraphicsItem *selectedItem : selectedItems) {
        for (int i = 0; i < annotationItems.size(); ++i) {
            if (annotationItems[i] == selectedItem) {
                return i;
            }
        }
    }

    return -1;
}

QRectF MainWindow::annotationSceneRect(QGraphicsRectItem *item) const
{
    if (!item) {
        return QRectF();
    }

    return item->mapRectToScene(item->rect()).normalized();
}

void MainWindow::setAnnotationSceneRect(int index, const QRectF &sceneRect)
{
    if (index < 0 || index >= annotationItems.size()) {
        return;
    }

    QGraphicsRectItem *item = annotationItems[index];
    if (!item) {
        return;
    }

    QRectF fixedRect = sceneRect.normalized();

    // 限制在图片范围内
    QRectF imageRect(0, 0, currentImgWidth, currentImgHeight);
    fixedRect = fixedRect.intersected(imageRect);

    if (fixedRect.width() < 1.0 || fixedRect.height() < 1.0) {
        return;
    }

    // 关键：pos 保存左上角，rect 保存局部宽高
    item->setPos(fixedRect.topLeft());
    item->setRect(0, 0, fixedRect.width(), fixedRect.height());

    // 类别文字固定在框左上角
    if (index < annotationTextItems.size() && annotationTextItems[index]) {
        annotationTextItems[index]->setPos(0, 0);
    }

    if (index < rectList.size()) {
        rectList[index] = fixedRect;
    }

    item->setSelected(true);
}

void MainWindow::syncAnnotationFromItem(int index)
{
    if (index < 0 || index >= annotationItems.size()) {
        return;
    }

    QRectF sceneRect = annotationSceneRect(annotationItems[index]);

    QRectF imageRect(0, 0, currentImgWidth, currentImgHeight);
    sceneRect = sceneRect.intersected(imageRect);

    if (index < rectList.size()) {
        rectList[index] = sceneRect;
    }
}

void MainWindow::syncAllAnnotationRects()
{
    for (int i = 0; i < annotationItems.size(); ++i) {
        syncAnnotationFromItem(i);
    }

    refreshAnnotationTable();
    syncCurrentGeometryControls();
    updateAnnotationStatus();
}

void MainWindow::onAnnotationInteractionFinished()
{
    syncAllAnnotationRects();
}

QRectF MainWindow::currentAnnotationRect(int index) const
{
    if (index >= 0 && index < annotationItems.size() && annotationItems[index]) {
        return annotationSceneRect(annotationItems[index]);
    }

    if (index >= 0 && index < rectList.size()) {
        return rectList[index];
    }

    return QRectF();
}

void MainWindow::updateAnnotationStatus()
{
    const QString imageInfo = currentImageIndex >= 0 && !datasetImages.isEmpty()
        ? QString("，图片：%1/%2").arg(currentImageIndex + 1).arg(datasetImages.size())
        : QString();
    statusBar()->showMessage(QString("标注框：%1，类别：%2%3")
                                 .arg(labelList ? labelList->count() : 0)
                                 .arg(classNames.size())
                                 .arg(imageInfo));
    updateImageNavigationStatus();
}

void MainWindow::zoomInView()
{
    if (QGraphicsView *view = activeGraphicsView()) {
        view->scale(1.25, 1.25);
        statusBar()->showMessage("已放大图像");
    }
}

void MainWindow::zoomOutView()
{
    if (QGraphicsView *view = activeGraphicsView()) {
        view->scale(0.8, 0.8);
        statusBar()->showMessage("已缩小图像");
    }
}

void MainWindow::resetActiveView()
{
    if (QGraphicsView *view = activeGraphicsView()) {
        view->resetTransform();
        if (view->scene() && !view->scene()->itemsBoundingRect().isEmpty()) {
            view->fitInView(view->scene()->itemsBoundingRect(), Qt::KeepAspectRatio);
        }
        statusBar()->showMessage("图像视图已适应窗口");
    }
}

void MainWindow::rotateLeftView()
{
    if (QGraphicsView *view = activeGraphicsView()) {
        view->rotate(-90);
        statusBar()->showMessage("图像已左旋");
    }
}

void MainWindow::rotateRightView()
{
    if (QGraphicsView *view = activeGraphicsView()) {
        view->rotate(90);
        statusBar()->showMessage("图像已右旋");
    }
}

void MainWindow::refreshHistory()
{
    // 从数据库读取最近推理任务，左侧显示任务摘要，右侧再按选中任务展示检测框明细。
    const QList<InferenceRunRecord> runs = databaseManager.inferenceRuns();

    historyTable->setRowCount(0);
    historyDetectionTable->setRowCount(0);
    historyDetail->clear();

    if (runs.isEmpty()) {
        if (!databaseManager.lastError().isEmpty()) {
            historyDetail->setPlainText("暂无推理记录，或查询失败: " + databaseManager.lastError());
        } else {
            historyDetail->setPlainText("暂无推理记录。");
        }
        return;
    }

    historyTable->setRowCount(runs.size());
    for (int row = 0; row < runs.size(); ++row) {
        const InferenceRunRecord &run = runs[row];

        QTableWidgetItem *idItem = readOnlyItem(QString::number(run.id));
        idItem->setData(Qt::UserRole, run.id);
        historyTable->setItem(row, 0, idItem);
        historyTable->setItem(row, 1, readOnlyItem(run.startedAt));
        historyTable->setItem(row, 2, readOnlyItem(run.status));
        historyTable->setItem(row, 3, readOnlyItem(QString::number(run.detectionCount)));
        historyTable->setItem(row, 4, readOnlyItem(run.imagePath));
        historyTable->setItem(row, 5, readOnlyItem(run.modelPath));
        historyTable->setItem(row, 6, readOnlyItem(run.message));
    }

    historyTable->selectRow(0);
    loadHistoryDetections(0, 0);
}

void MainWindow::loadHistoryDetections(int row, int)
{
    if (row < 0 || row >= historyTable->rowCount()) {
        return;
    }

    QTableWidgetItem *idItem = historyTable->item(row, 0);
    if (!idItem) {
        return;
    }

    const int runId = idItem->data(Qt::UserRole).toInt();
    const QList<DetectionRecord> detections = databaseManager.detectionsForRun(runId);

    historyDetectionTable->setRowCount(detections.size());
    for (int detRow = 0; detRow < detections.size(); ++detRow) {
        const DetectionRecord &detection = detections[detRow];
        historyDetectionTable->setItem(detRow, 0, readOnlyItem(QString::number(detection.id)));
        historyDetectionTable->setItem(detRow, 1, readOnlyItem(QString::number(detection.classId)));
        historyDetectionTable->setItem(detRow, 2, readOnlyItem(detection.className));
        historyDetectionTable->setItem(detRow, 3, readOnlyItem(QString::number(detection.confidence, 'f', 2)));
        historyDetectionTable->setItem(detRow, 4, readOnlyItem(QString::number(detection.x, 'f', 1)));
        historyDetectionTable->setItem(detRow, 5, readOnlyItem(QString::number(detection.y, 'f', 1)));
        historyDetectionTable->setItem(detRow, 6, readOnlyItem(QString::number(detection.width, 'f', 1)));
        historyDetectionTable->setItem(detRow, 7, readOnlyItem(QString::number(detection.height, 'f', 1)));
    }

    const QString startedAt = historyTable->item(row, 1) ? historyTable->item(row, 1)->text() : "";
    const QString status = historyTable->item(row, 2) ? historyTable->item(row, 2)->text() : "";
    const QString count = historyTable->item(row, 3) ? historyTable->item(row, 3)->text() : "0";
    const QString imagePath = historyTable->item(row, 4) ? historyTable->item(row, 4)->text() : "";
    const QString modelPath = historyTable->item(row, 5) ? historyTable->item(row, 5)->text() : "";
    const QString message = historyTable->item(row, 6) ? historyTable->item(row, 6)->text() : "";

    historyDetail->setPlainText(
        "推理任务 ID: " + QString::number(runId) + "\n"
        "开始时间: " + startedAt + "\n"
        "任务状态: " + status + "\n"
        "检测目标数: " + count + "\n\n"
        "图片路径:\n" + imagePath + "\n\n"
        "模型路径:\n" + modelPath + "\n\n"
        "备注:\n" + message
    );
}

// === 核心业务逻辑 ===

void MainWindow::openImage()
{
    QString fileName = QFileDialog::getOpenFileName(this, "载入服装样本", "", inferenceImageFilter());
    if (fileName.isEmpty()) return;

    autoSaveCurrentLabels();
    currentDatasetDir.clear();
    datasetImages.clear();
    currentImageIndex = -1;
    if (imageList) {
        imageList->clear();
    }
    loadImageFile(fileName, true);
}

void MainWindow::openImageFolder()
{
    const QString dir = QFileDialog::getExistingDirectory(this, "选择图片文件夹");
    if (dir.isEmpty()) {
        return;
    }

    autoSaveCurrentLabels();
    currentDatasetDir = dir;
    datasetImages = collectImageFiles(dir);
    currentImageIndex = -1;

    imageList->clear();
    for (const QString &path : datasetImages) {
        imageList->addItem(QFileInfo(path).fileName());
    }

    if (datasetImages.isEmpty()) {
        QMessageBox::information(this, "提示", "该文件夹下未找到图片。支持 png/jpg/jpeg/bmp/webp/tif/tiff。 ");
        updateImageNavigationStatus();
        return;
    }

    loadDatasetImage(0);
}

void MainWindow::loadPreviousImage()
{
    if (currentImageIndex > 0) {
        loadDatasetImage(currentImageIndex - 1);
    }
}

void MainWindow::loadNextImage()
{
    if (currentImageIndex >= 0 && currentImageIndex < datasetImages.size() - 1) {
        loadDatasetImage(currentImageIndex + 1);
    }
}

void MainWindow::saveCurrentLabelFile()
{
    if (currentImgPath.isEmpty()) {
        QMessageBox::warning(this, "提示", "请先打开图片。 ");
        return;
    }
    QFileInfo imgInfo(currentImgPath);
    const QString txtPath = imgInfo.absolutePath() + "/" + imgInfo.completeBaseName() + ".txt";
    saveLabelsToPath(txtPath, true);
}

void MainWindow::selectDataset()
{
    // 弹出文件选择框，专门过滤 .yaml 或 .yml 文件
    QString fileName = QFileDialog::getOpenFileName(
        this,
        "选择 YOLO 数据集配置文件",
        "",
        "YAML 配置文件 (*.yaml *.yml)"
        );

    // 如果用户选了文件（没有点击取消），就把路径填入输入框
    if (!fileName.isEmpty()) {
        editDataPath->setText(fileName);
        QStringList names;
        QString error;
        if (loadClassNamesFromYaml(fileName, &names, &error)) {
            applyClassNames(names, "data.yaml");
        } else {
            statusBar()->showMessage(error);
        }
    }
}

void MainWindow::selectTrainImagesDir()
{
    const QString dir = QFileDialog::getExistingDirectory(this, "选择训练集图片目录");
    if (!dir.isEmpty()) {
        editTrainImagesPath->setText(dir);
    }
}

void MainWindow::selectValImagesDir()
{
    const QString dir = QFileDialog::getExistingDirectory(this, "选择验证集图片目录");
    if (!dir.isEmpty()) {
        editValImagesPath->setText(dir);
    }
}

void MainWindow::selectBaseModel()
{
    const QString fileName = QFileDialog::getOpenFileName(this, "选择基础模型", "", "PyTorch 权重 (*.pt);;所有文件 (*.*)");
    if (!fileName.isEmpty()) {
        editBaseModelPath->setText(fileName);
    }
}

void MainWindow::onBoxDrawn(QGraphicsRectItem *rectItem)
{
    bool ok = false;
    const QStringList &items = classNames;
    QString label = QInputDialog::getItem(this, "属性标定", "指定类别:", items, 0, false, &ok);

    if (ok && !label.isEmpty()) {
        rectItem->setFlag(QGraphicsItem::ItemIsSelectable, true);
        rectItem->setFlag(QGraphicsItem::ItemIsMovable, true);
        rectItem->setFlag(QGraphicsItem::ItemSendsGeometryChanges, true);
        rectItem->setCursor(Qt::SizeAllCursor);

        rectItem->setData(0, annotationItems.size());

        labelList->addItem(label);

        annotationItems.append(rectItem);
        rectList.append(annotationSceneRect(rectItem));

        QGraphicsTextItem *text = scene->addText(label);
        text->setDefaultTextColor(QColor("#F56C6C"));
        text->setParentItem(rectItem);
        text->setAcceptedMouseButtons(Qt::NoButton);

        // 关键：文字是子项，所以位置用局部坐标
        text->setPos(0, 0);

        annotationTextItems.append(text);

        refreshAnnotationTable();
        selectAnnotationRow(annotationItems.size() - 1);
        syncCurrentGeometryControls();
        updateAnnotationStatus();
    } else {
        scene->removeItem(rectItem);
        delete rectItem;
    }
}

void MainWindow::deleteSelectedAnnotation()
{
    const int index = selectedAnnotationIndex();
    if (index < 0) {
        QMessageBox::information(this, "Info", "Please select an annotation first.");
        return;
    }

    QGraphicsRectItem *item = annotationItems.value(index, nullptr);
    if (item) {
        scene->removeItem(item);
        delete item;
    }

    annotationItems.removeAt(index);
    annotationTextItems.removeAt(index);
    rectList.removeAt(index);
    delete labelList->takeItem(index);

    for (int i = 0; i < annotationItems.size(); ++i) {
        if (annotationItems[i]) {
            annotationItems[i]->setData(0, i);
        }
    }

    refreshAnnotationTable();
    if (!annotationItems.isEmpty()) {
        selectAnnotationRow(qMin(index, annotationItems.size() - 1));
    }
    updateAnnotationStatus();
}

void MainWindow::changeSelectedAnnotationClass()
{
    const int index = selectedAnnotationIndex();
    if (index < 0) {
        QMessageBox::information(this, "Info", "Please select an annotation first.");
        return;
    }

    bool ok = false;
    const QString currentLabel = labelList->item(index) ? labelList->item(index)->text() : QString();
    const int currentIndex = qMax(0, classNames.indexOf(currentLabel));
    QString label = QInputDialog::getItem(this, "Class", "Select class:", classNames, currentIndex, false, &ok);
    if (!ok || label.isEmpty()) {
        return;
    }

    labelList->item(index)->setText(label);
    if (index < annotationTextItems.size() && annotationTextItems[index]) {
        annotationTextItems[index]->setPlainText(label);
    }

    refreshAnnotationTable();
    updateAnnotationStatus();
}

void MainWindow::addClassName()
{
    bool ok = false;
    QString label = QInputDialog::getText(this, "Add Class", "Class name:", QLineEdit::Normal, "", &ok).trimmed();
    if (!ok || label.isEmpty()) {
        return;
    }

    if (classNames.contains(label)) {
        QMessageBox::information(this, "Info", "Class already exists.");
        return;
    }

    classNames.append(label);
    updateAnnotationStatus();
}

void MainWindow::deleteClassName()
{
    bool ok = false;
    QString label = QInputDialog::getItem(this, "Delete Class", "Class name:", classNames, 0, false, &ok);
    if (!ok || label.isEmpty()) {
        return;
    }

    for (int i = 0; i < labelList->count(); ++i) {
        if (labelList->item(i)->text() == label) {
            QMessageBox::warning(this, "Warning", "This class is used by annotations. Change or delete those boxes first.");
            return;
        }
    }

    classNames.removeAll(label);
    updateAnnotationStatus();
}

void MainWindow::onLabelListCurrentRowChanged(int row)
{
    if (row >= 0) {
        selectAnnotationRow(row);
    }
}

void MainWindow::onAnnotationTableCurrentCellChanged(int row, int)
{
    if (row >= 0) {
        selectAnnotationRow(row);
    }
}

void MainWindow::onSceneSelectionChanged()
{
    if (suppressAnnotationSelection) {
        return;
    }
    const QList<QGraphicsItem *> selected = scene->selectedItems();
    for (QGraphicsItem *item : selected) {
        for (int i = 0; i < annotationItems.size(); ++i) {
            if (annotationItems[i] == item) {
                selectAnnotationRow(i);
                refreshAnnotationTable();
                return;
            }
        }
    }
}

void MainWindow::applyAnnotationGeometry()
{
    const int index = selectedAnnotationIndex();
    if (index < 0 || index >= annotationItems.size()) {
        QMessageBox::information(this, "提示", "请先选择一个标注框。");
        return;
    }

    QRectF newRect(
        spinAnnoX->value(),
        spinAnnoY->value(),
        spinAnnoW->value(),
        spinAnnoH->value()
        );

    if (newRect.width() < 1.0 || newRect.height() < 1.0) {
        QMessageBox::warning(this, "提示", "宽和高必须大于 1。");
        return;
    }

    QRectF imageRect(0, 0, currentImgWidth, currentImgHeight);
    newRect = newRect.intersected(imageRect);

    if (newRect.width() < 1.0 || newRect.height() < 1.0) {
        QMessageBox::warning(this, "提示", "修改后的标注框超出图片范围。");
        return;
    }

    setAnnotationSceneRect(index, newRect);

    refreshAnnotationTable();
    selectAnnotationRow(index);
    syncCurrentGeometryControls();
    updateAnnotationStatus();
}


void MainWindow::exportLabels()
{
    saveCurrentLabelFile();
}

// === Python 进程控制逻辑 ===

void MainWindow::startTraining()
{
    // 训练入口：收集界面参数、创建数据库运行记录、初始化进度状态，然后启动 train.py。
    btnTrain->setEnabled(false);
    textLog->clear();
    textLog->append(">> 开始调度 Python 引擎...");

    // 自动清理多余的双引号
    QString dataPath;
    QString dataYamlError;
    if (!editTrainImagesPath->text().trimmed().isEmpty()
        || !editValImagesPath->text().trimmed().isEmpty()) {
        if (!writeGeneratedTrainingYaml(&dataPath, &dataYamlError)) {
            QMessageBox::warning(this, "训练数据配置错误", dataYamlError);
            btnTrain->setEnabled(true);
            return;
        }
        editDataPath->setText(dataPath);
        textLog->append(">> 已根据训练集/验证集目录生成 data.yaml: " + dataPath);
    } else {
        dataPath = editDataPath->text().remove("\"").trimmed();
    }

    if (dataPath.isEmpty()) {
        QMessageBox::warning(this, "提示", "请先选择 data.yaml，或选择训练集/验证集图片目录。");
        btnTrain->setEnabled(true);
        return;
    }

    // 获取两个参数
    QString epochs = QString::number(spinEpoch->value());
    QString batchSize = QString::number(spinBatch->value()); // 获取 Batch Size
    QString imageSize = QString::number(spinImageSize->value());
    QString device = comboDevice->currentText().trimmed();
    QString baseModel = editBaseModelPath->text().remove("\"").trimmed();
    QString learningRate = QString::number(spinLearningRate->value(), 'f', 5);
    QString optimizer = comboOptimizer->currentText();
    if (baseModel.isEmpty()) {
        baseModel = "yolov8n.pt";
    }
    if (device.isEmpty()) {
        device = "cpu";
    }

    currentTrainingModelPath.clear();
    currentTrainingMetricsPath.clear();
    currentTrainingRunDir.clear();
    currentTrainingResultsImagePath.clear();
    currentTrainingArgsPath.clear();
    currentTrainingDataPath = dataPath;
    currentTrainingBaseModel = baseModel;
    currentTrainingDevice = device;
    currentTrainingLatestLine.clear();
    currentTrainingStartedAt = QDateTime::currentDateTime();
    currentTrainingTotalEpochs = spinEpoch->value();
    currentTrainingCurrentEpoch = 0;
    currentTrainingPrecision = -1.0;
    currentTrainingRecall = -1.0;
    currentTrainingMap50 = -1.0;
    currentTrainingMap5095 = -1.0;
    updateTrainingProgressSummary("准备启动训练", "等待 Python 引擎启动...");
    resetTrainingMetricsVisualization("训练进行中，完成后自动绘制指标曲线。");
    currentTrainingRunId = databaseManager.createTrainingRun(dataPath,
                                                             spinEpoch->value(),
                                                             spinBatch->value(),
                                                             spinImageSize->value(),
                                                             device,
                                                             baseModel,
                                                             spinLearningRate->value(),
                                                             optimizer);
    if (currentTrainingRunId < 0) {
        textLog->append("<font color=\"#E6A23C\">>> Failed to create training database record: "
                        + databaseManager.lastError().toHtmlEscaped()
                        + "</font>");
    }

    QStringList arguments;
    arguments << "--data" << dataPath
              << "--epochs" << epochs
              << "--batch" << batchSize
              << "--model" << baseModel
              << "--imgsz" << imageSize
              << "--device" << device
              << "--lr0" << learningRate
              << "--optimizer" << optimizer;

    if (!startPython(pythonProcess, "train.py", arguments, textLog)) {
        databaseManager.finishTrainingRun(currentTrainingRunId,
                                          "failed",
                                          "",
                                          "",
                                          "Python process failed to start");
        btnTrain->setEnabled(true);
        updateTrainingProgressSummary("启动失败", "Python 进程启动失败");
    } else {
        updateTrainingProgressSummary("训练进程已启动", "正在等待训练日志...");
    }
}

void MainWindow::readPythonOutput()
{
    // train.py 会通过 QT_TRAIN_MODEL 返回模型路径；普通日志继续用于刷新训练进度摘要。
    QString text = cleanProcessText(pythonProcess->readAllStandardOutput());

    if(!text.isEmpty()) {
        textLog->moveCursor(QTextCursor::End);
        textLog->insertPlainText(text);

        const QStringList lines = text.split(QRegularExpression("[\\r\\n]+"), Qt::SkipEmptyParts);
        for (QString line : lines) {
            line = line.trimmed();
            if (line.startsWith("QT_TRAIN_MODEL:")) {
                currentTrainingModelPath = line.mid(QString("QT_TRAIN_MODEL:").length()).trimmed();
                QDir runDir(QFileInfo(currentTrainingModelPath).absoluteDir());
                runDir.cdUp();
                currentTrainingRunDir = runDir.absolutePath();
                currentTrainingMetricsPath = runDir.filePath("results.csv");
                currentTrainingResultsImagePath = runDir.filePath("results.png");
                currentTrainingArgsPath = runDir.filePath("args.yaml");
                updateTrainingProgressSummary("训练产物已生成", currentTrainingModelPath);
            } else if (line.startsWith("QT_DATA_YAML:")) {
                currentTrainingDataPath = line.mid(QString("QT_DATA_YAML:").length()).trimmed();
                textLog->append(">> Training data yaml: " + currentTrainingDataPath);
                updateTrainingProgressSummary("训练数据配置已修复", currentTrainingDataPath);
            } else {
                updateTrainingProgressFromLine(line);
            }
        }
    }
}

void MainWindow::readPythonError()
{
    QString text = cleanProcessText(pythonProcess->readAllStandardError());

    if(!text.isEmpty()) {
        // 为了保持醒目，如果是错误流输出，我们给它加上 HTML 颜色后再插入
        textLog->moveCursor(QTextCursor::End);
        textLog->insertHtml("<font color=\"#E6A23C\">" + text.toHtmlEscaped() + "</font>");
        const QStringList lines = text.split(QRegularExpression("[\\r\\n]+"), Qt::SkipEmptyParts);
        for (QString line : lines) {
            updateTrainingProgressFromLine(line);
        }
    }
}

void MainWindow::processFinished(int exitCode, QProcess::ExitStatus exitStatus)
{
    // 训练进程结束后统一收集模型、results.csv、results.png、args.yaml，并保存最终指标到数据库。
    btnTrain->setEnabled(true);
    auto refreshTrainingArtifactPaths = [this]() {
        if (currentTrainingRunDir.isEmpty() && !currentTrainingModelPath.isEmpty()) {
            QDir runDir(QFileInfo(currentTrainingModelPath).absoluteDir());
            if (runDir.cdUp()) {
                currentTrainingRunDir = runDir.absolutePath();
            }
        }
        if (currentTrainingRunDir.isEmpty() && !currentTrainingMetricsPath.isEmpty()) {
            currentTrainingRunDir = QFileInfo(currentTrainingMetricsPath).absolutePath();
        }
        if (!currentTrainingRunDir.isEmpty()) {
            QDir runDir(currentTrainingRunDir);
            if (currentTrainingMetricsPath.isEmpty()) {
                currentTrainingMetricsPath = runDir.filePath("results.csv");
            }
            if (currentTrainingResultsImagePath.isEmpty()) {
                currentTrainingResultsImagePath = runDir.filePath("results.png");
            }
            if (currentTrainingArgsPath.isEmpty()) {
                currentTrainingArgsPath = runDir.filePath("args.yaml");
            }
        }
        if (!QFileInfo::exists(currentTrainingMetricsPath)) {
            currentTrainingMetricsPath.clear();
        }
        if (!QFileInfo::exists(currentTrainingResultsImagePath)) {
            currentTrainingResultsImagePath.clear();
        }
        if (!QFileInfo::exists(currentTrainingArgsPath)) {
            currentTrainingArgsPath.clear();
        }
    };
    refreshTrainingArtifactPaths();

    if (exitStatus == QProcess::NormalExit && exitCode == 0) {
        if (currentTrainingTotalEpochs > 0) {
            currentTrainingCurrentEpoch = currentTrainingTotalEpochs;
        }
        if (!currentTrainingModelPath.isEmpty()) {
            textLog->append(">> Model: " + currentTrainingModelPath);
            if (editQuantWeightsPath) {
                editQuantWeightsPath->setText(currentTrainingModelPath);
            }
        }
        if (!currentTrainingMetricsPath.isEmpty()) {
            textLog->append(">> Metrics: " + currentTrainingMetricsPath);
        }
        if (!currentTrainingRunDir.isEmpty()) {
            textLog->append(">> Run dir: " + currentTrainingRunDir);
        }
        if (!currentTrainingResultsImagePath.isEmpty()) {
            textLog->append(">> Results image: " + currentTrainingResultsImagePath);
        }
        if (!currentTrainingArgsPath.isEmpty()) {
            textLog->append(">> Args: " + currentTrainingArgsPath);
        }
        if (!currentTrainingMetricsPath.isEmpty()
            && parseTrainingMetrics(currentTrainingMetricsPath,
                                    &currentTrainingPrecision,
                                    &currentTrainingRecall,
                                    &currentTrainingMap50,
                                    &currentTrainingMap5095)) {
            textLog->append(">> Precision: " + QString::number(currentTrainingPrecision, 'f', 4)
                            + ", Recall: " + QString::number(currentTrainingRecall, 'f', 4)
                            + ", mAP50: " + QString::number(currentTrainingMap50, 'f', 4)
                            + ", mAP50-95: " + QString::number(currentTrainingMap5095, 'f', 4));
        } else {
            textLog->append("<font color=\"#E6A23C\">>> 未能解析 results.csv 中的性能指标。</font>");
        }
        updateTrainingSummary(currentTrainingPrecision,
                              currentTrainingRecall,
                              currentTrainingMap50,
                              currentTrainingMap5095);
        if (trainingProgressBar) {
            trainingProgressBar->setValue(100);
            trainingProgressBar->setFormat("100%  训练完成");
        }
        if (!currentTrainingMetricsPath.isEmpty()) {
            updateTrainingMetricsVisualization(currentTrainingMetricsPath);
        }
        if (databaseManager.finishTrainingRun(currentTrainingRunId,
                                              "success",
                                              currentTrainingModelPath,
                                              currentTrainingMetricsPath,
                                              "Training finished",
                                              currentTrainingPrecision,
                                              currentTrainingRecall,
                                              currentTrainingMap50,
                                              currentTrainingMap5095,
                                              currentTrainingRunDir,
                                              currentTrainingResultsImagePath,
                                              currentTrainingArgsPath)) {
            textLog->append(">> 训练结果已保存到数据库。");
        } else {
            textLog->append("<font color=\"#E6A23C\">>> 训练结果入库失败: "
                            + databaseManager.lastError().toHtmlEscaped()
                            + "</font>");
        }
        statusBar()->showMessage("Training finished");
        textLog->append("\n<b><font color=\"#67C23A\">Training finished.</font></b>");
    } else {
        const QString message = "Training failed, exit code: " + QString::number(exitCode);
        updateTrainingProgressSummary("训练失败", message);
        if (trainingProgressBar) {
            trainingProgressBar->setFormat("训练失败");
        }
        if (!databaseManager.finishTrainingRun(currentTrainingRunId,
                                               "failed",
                                               currentTrainingModelPath,
                                               currentTrainingMetricsPath,
                                               message,
                                               currentTrainingPrecision,
                                               currentTrainingRecall,
                                               currentTrainingMap50,
                                               currentTrainingMap5095,
                                               currentTrainingRunDir,
                                               currentTrainingResultsImagePath,
                                               currentTrainingArgsPath)) {
            textLog->append("<font color=\"#E6A23C\">>> 训练失败记录入库失败: "
                            + databaseManager.lastError().toHtmlEscaped()
                            + "</font>");
        }
        statusBar()->showMessage(message);
        textLog->append("\n<b><font color=\"#F56C6C\">" + message + "</font></b>");
    }
}

// --- 选择文件逻辑 ---
void MainWindow::selectQuantWeights()
{
    QString fileName = QFileDialog::getOpenFileName(this,
                                                    "选择待量化模型",
                                                    "",
                                                    "PyTorch 权重 (*.pt);;所有文件 (*.*)");
    if (!fileName.isEmpty()) {
        editQuantWeightsPath->setText(fileName);
    }
}

void MainWindow::selectQuantDataset()
{
    QString fileName = QFileDialog::getOpenFileName(this, "选择 YAML 配置文件", "", "YAML (*.yaml *.yml)");
    if (!fileName.isEmpty()) {
        editQuantDataPath->setText(fileName);
        QStringList names;
        QString error;
        if (loadClassNamesFromYaml(fileName, &names, &error)) {
            applyClassNames(names, "量化 data.yaml");
        } else {
            quantLog->append("<font color=\"#E6A23C\">>> " + error.toHtmlEscaped() + "</font>");
        }
    }
}

void MainWindow::selectInferModel() {
    QString fileName = QFileDialog::getOpenFileName(this,
                                                    "选择推理模型",
                                                    "",
                                                    "模型文件 (*.onnx *.pt);;ONNX 模型 (*.onnx);;PyTorch 权重 (*.pt);;所有文件 (*.*)");
    if (!fileName.isEmpty()) {
        editInferModelPath->setText(fileName);
        currentInferenceModelPath = fileName;
    }
}

void MainWindow::selectInferImage() {
    QString fileName = QFileDialog::getOpenFileName(this, "选择待推理图片", "", inferenceImageFilter());
    if (!fileName.isEmpty()) {
        inferImgPath = fileName;
        editInferImgPath->setText(fileName);
        // 预览图片
        inferScene->clear();
        inferScene->addPixmap(QPixmap(fileName));
        inferView->fitInView(inferScene->itemsBoundingRect(), Qt::KeepAspectRatio);
        inferResultTable->setRowCount(0);
        statusBar()->showMessage("已选择推理图片：" + fileName);
    }
}

// --- 量化逻辑 ---
void MainWindow::startQuantization()
{
    // 量化入口：校验待导出模型和校准数据集，创建数据库记录，然后调用 export.py 导出 ONNX/INT8。
    const QString dataPath = editQuantDataPath->text().remove("\"").trimmed();
    const QString weightsPath = editQuantWeightsPath->text().remove("\"").trimmed();

    if (weightsPath.isEmpty() || !QFileInfo::exists(weightsPath)) {
        QMessageBox::warning(this, "提示", "请先选择有效的待量化模型 best.pt。 ");
        return;
    }
    if (dataPath.isEmpty() || !QFileInfo::exists(dataPath)) {
        QMessageBox::warning(this, "提示", "请先选择用于量化校准的数据集 data.yaml。 ");
        return;
    }

    btnQuantize->setEnabled(false);
    quantLog->clear();
    quantLog->append(">> 正在调度 Python 引擎进行模型量化...");
    quantLog->append(">> 待量化模型: " + weightsPath);
    quantLog->append(">> 校准数据集: " + dataPath);

    currentQuantizedModelPath.clear();
    const QString baseOutput = QFileInfo(weightsPath).absolutePath() + "/" + QFileInfo(weightsPath).completeBaseName() + ".onnx";
    const QString predictedOutput = checkInt8->isChecked()
        ? QFileInfo(weightsPath).absolutePath() + "/" + QFileInfo(weightsPath).completeBaseName() + "_int8.onnx"
        : baseOutput;
    const QString precision = checkInt8->isChecked() ? "INT8" : "FP32";
    currentQuantizationRunId = databaseManager.createQuantizationRun(weightsPath, predictedOutput, dataPath, precision);
    if (currentQuantizationRunId < 0) {
        quantLog->append("<font color=\"#E6A23C\">>> 数据库记录创建失败: "
                         + databaseManager.lastError().toHtmlEscaped()
                         + "</font>");
    }

    QStringList args;
    args << "--weights" << weightsPath
         << "--data" << dataPath
         << "--imgsz" << QString::number(spinImageSize->value());
    if (checkInt8->isChecked()) {
        args << "--int8";
    }

    if (!startPython(quantProcess, "export.py", args, quantLog)) {
        databaseManager.finishQuantizationRun(currentQuantizationRunId, "failed", "Python 进程启动失败");
        btnQuantize->setEnabled(true);
    }
}

void MainWindow::readQuantOutput() {
    QString text = cleanProcessText(quantProcess->readAllStandardOutput());

    quantLog->moveCursor(QTextCursor::End);
    quantLog->insertPlainText(text);

    const QStringList lines = text.split('\n', Qt::SkipEmptyParts);
    for (QString line : lines) {
        line = line.trimmed();
        if (line.startsWith("QT_QUANT_MODEL:")) {
            currentQuantizedModelPath = line.mid(QString("QT_QUANT_MODEL:").length()).trimmed();
        }
    }
}

void MainWindow::quantizationFinished(int exitCode, QProcess::ExitStatus exitStatus)
{
    btnQuantize->setEnabled(true);

    if (currentQuantizedModelPath.isEmpty()) {
        const QString weightsPath = editQuantWeightsPath->text().remove("\"").trimmed();
        const QString suffix = checkInt8->isChecked() ? "_int8.onnx" : ".onnx";
        const QString guessedPath = QFileInfo(weightsPath).absolutePath()
                                    + "/" + QFileInfo(weightsPath).completeBaseName()
                                    + suffix;
        if (QFileInfo::exists(guessedPath)) {
            currentQuantizedModelPath = guessedPath;
        }
    }

    if (exitStatus == QProcess::NormalExit && exitCode == 0) {
        quantLog->append("\n✅ 量化导出任务完成！");
        if (!currentQuantizedModelPath.isEmpty()) {
            quantLog->append(">> 当前量化模型: " + currentQuantizedModelPath);
            editInferModelPath->setText(currentQuantizedModelPath);
            currentInferenceModelPath = currentQuantizedModelPath;
            comboInferEngine->setCurrentText("C++ ONNX Runtime加载ONNX模型");
        }
        databaseManager.finishQuantizationRun(currentQuantizationRunId,
                                              "success",
                                              currentQuantizedModelPath);
    } else {
        const QString message = "量化进程失败，退出码: " + QString::number(exitCode);
        quantLog->append("<font color=\"#F56C6C\">>> " + message.toHtmlEscaped() + "</font>");
        databaseManager.finishQuantizationRun(currentQuantizationRunId, "failed", message);
    }
}

// --- 推理逻辑与原生绘图 ---
void MainWindow::runInference() {
    // 推理入口：先准备画布和数据库任务，再按用户选择走 C++ ONNX 或 Python 推理路径。
    if (inferImgPath.isEmpty()) {
        QMessageBox::warning(this, "提示", "请先选择待推理图片。");
        return;
    }

    btnInfer->setEnabled(false);
    inferLog->clear();
    inferLog->append(">> 启动 ONNX 量化模型推理引擎...");
    inferResultTable->setRowCount(0);

    // 重新加载干净的图片，清除之前的框
    inferScene->clear();
    inferScene->addPixmap(QPixmap(inferImgPath));

    currentInferenceModelPath = editInferModelPath->text().remove("\"").trimmed();
    if (currentInferenceModelPath.isEmpty()) {
        currentInferenceModelPath = comboInferEngine->currentText().startsWith("C++")
                                        ? quantizedWeightsPath()
                                        : defaultWeightsPath();
        editInferModelPath->setText(currentInferenceModelPath);
    }
    if (!QFileInfo::exists(currentInferenceModelPath)) {
        inferLog->append("<font color=\"#F56C6C\">>> 找不到推理模型: "
                         + currentInferenceModelPath.toHtmlEscaped()
                         + "</font>");
        btnInfer->setEnabled(true);
        return;
    }

    if (!currentInferenceModelPath.endsWith(".onnx", Qt::CaseInsensitive)) {
        inferLog->append("<font color=\"#E6A23C\">>> 未找到 ONNX 量化模型，临时回退到 PyTorch 权重。</font>");
    }
    inferLog->append(">> 使用模型: " + currentInferenceModelPath);

    currentInferenceRunId = databaseManager.createInferenceRun(currentInferenceModelPath, inferImgPath);
    if (currentInferenceRunId < 0) {
        inferLog->append("<font color=\"#E6A23C\">>> 数据库记录创建失败: "
                         + databaseManager.lastError().toHtmlEscaped()
                         + "</font>");
    }

    if (comboInferEngine->currentText().startsWith("C++")) {
#ifdef USE_ONNXRUNTIME
        const bool ok = runCppQuantizedInference();
        btnInfer->setEnabled(true);
        inferView->fitInView(inferScene->itemsBoundingRect(), Qt::KeepAspectRatio);

        if (ok) {
            const QString message = "C++ ONNX Runtime 推理完成，检测目标数: "
                                    + QString::number(inferResultTable->rowCount());
            databaseManager.finishInferenceRun(currentInferenceRunId, "success", message);
            inferLog->append("✅ C++ ONNX Runtime 推理完成，结果已渲染并写入数据库！");
            statusBar()->showMessage(message);
        } else {
            databaseManager.finishInferenceRun(currentInferenceRunId,
                                               "failed",
                                               "C++ ONNX Runtime 推理失败");
            statusBar()->showMessage("C++ ONNX Runtime 推理失败");
        }

        refreshHistory();
        return;
#else
        inferLog->append("<font color=\"#E6A23C\">>> 当前程序未编译 ONNX Runtime C++ SDK，自动回退到 Python 推理。</font>");
        inferLog->append("<font color=\"#E6A23C\">>> 如需 C++ 推理，请安装 ONNX Runtime C++ SDK 并在 CMake 中设置 ONNXRUNTIME_DIR 后重新编译。</font>");
        comboInferEngine->setCurrentIndex(0);
#endif
    }

    QStringList args;
    args << "--weights" << currentInferenceModelPath
         << "--source" << inferImgPath
         << "--conf" << QString::number(spinInferConf->value(), 'f', 2);

    if (!startPython(inferProcess, "infer.py", args, inferLog)) {
        databaseManager.finishInferenceRun(currentInferenceRunId, "failed", "Python 进程启动失败");
        btnInfer->setEnabled(true);
    }
}

void MainWindow::readInferOutput() {
    // infer.py 使用简单文本协议回传结果：QT_NAMES 更新类别表，QT_BOX 回传一个检测框。
    QString text = cleanProcessText(inferProcess->readAllStandardOutput());
    QStringList lines = text.split('\n', Qt::SkipEmptyParts);


    for (QString line : lines) {
        line = line.trimmed();
        if (line.isEmpty()) continue;

        if (line.startsWith("QT_NAMES:")) {
            const QStringList names = line.mid(QString("QT_NAMES:").size()).split('|', Qt::SkipEmptyParts);
            if (!names.isEmpty()) {
                classNames = names;
                inferLog->append(QString(">> 已使用模型内置类别表，共 %1 类。").arg(classNames.size()));
            }
            continue;
        }

        // 【关键拦截点】解析 Python 传回的坐标暗号
        if (line.startsWith("QT_BOX:")) {
            QString dataStr = line.mid(7);
            QStringList parts = dataStr.split(",");
            if (parts.size() >= 6) {
                float x = parts[0].toFloat();
                float y = parts[1].toFloat();
                float w = parts[2].toFloat();
                float h = parts[3].toFloat();
                int cls_id = parts[4].toInt();
                float conf = parts[5].toFloat();

                // 使用 Qt 原生引擎在图片上画框
                QGraphicsRectItem *rectItem = inferScene->addRect(x, y, w, h, QPen(QColor("#F56C6C"), 3)); // 红色粗框

                // 画标签文本，带半透明黑色背景防看不清
                QString className = parts.size() >= 7 ? parts.mid(6).join(",").trimmed()
                                                       : classNames.value(cls_id, "unknown");
                if (className.isEmpty()) {
                    className = classNames.value(cls_id, QString("class_%1").arg(cls_id));
                }
                QString labelText = className + " " + QString::number(conf, 'f', 2);
                appendInferenceDetection(cls_id, className, conf, x, y, w, h);
                QGraphicsTextItem *textItem = inferScene->addText(labelText);
                textItem->setDefaultTextColor(Qt::white);

                // 绘制文本背景
                QGraphicsRectItem *bgItem = inferScene->addRect(textItem->boundingRect(), Qt::NoPen, QBrush(QColor(0, 0, 0, 150)));
                bgItem->setPos(x, y - 25);
                textItem->setPos(x, y - 25);

                // 确保文字在背景之上
                bgItem->setZValue(1);
                textItem->setZValue(2);
                rectItem->setZValue(1);

                if (!databaseManager.addDetection(currentInferenceRunId,
                                                  cls_id,
                                                  className,
                                                  conf,
                                                  x,
                                                  y,
                                                  w,
                                                  h)) {
                    inferLog->append("<font color=\"#E6A23C\">>> 检测结果入库失败: "
                                     + databaseManager.lastError().toHtmlEscaped()
                                     + "</font>");
                }
            }
        } else {
            // 普通文本日志输出到控制台
            inferLog->moveCursor(QTextCursor::End);
            inferLog->insertPlainText(line + "\n");
        }
    }
}

void MainWindow::inferenceFinished(int exitCode, QProcess::ExitStatus exitStatus)
{
    // 推理结束后恢复按钮、适配视图，并把任务最终状态写入数据库历史。
    btnInfer->setEnabled(true);
    inferView->fitInView(inferScene->itemsBoundingRect(), Qt::KeepAspectRatio);

    if (exitStatus == QProcess::NormalExit && exitCode == 0) {
        const QString message = "推理完成，检测目标数: " + QString::number(inferResultTable->rowCount());
        inferLog->append("✅ AI 视觉识别完成，结果已渲染于画板、结果表，并写入数据库！");
        databaseManager.finishInferenceRun(currentInferenceRunId, "success", message);
        statusBar()->showMessage(message);
    } else {
        const QString message = "推理进程失败，退出码: " + QString::number(exitCode);
        inferLog->append("<font color=\"#F56C6C\">>> " + message.toHtmlEscaped() + "</font>");
        databaseManager.finishInferenceRun(currentInferenceRunId, "failed", message);
    }

    refreshHistory();
}
