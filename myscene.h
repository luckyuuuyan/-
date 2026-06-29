#ifndef MYSCENE_H
#define MYSCENE_H

#include <QGraphicsScene>
#include <QGraphicsSceneMouseEvent>
#include <QGraphicsRectItem>

class MyScene : public QGraphicsScene
{
    Q_OBJECT
public:
    explicit MyScene(QObject *parent = nullptr);

signals:
    // 声明一个信号：当画完框时触发，并把画好的那个框传递出去
    void boxDrawn(QGraphicsRectItem *rectItem);

    // 新增：当标注框被移动或鼠标交互结束时，通知 MainWindow 同步坐标
    void annotationInteractionFinished();

protected:
    // 重写这三个鼠标事件
    void mousePressEvent(QGraphicsSceneMouseEvent *event) override;   // 鼠标按下
    void mouseMoveEvent(QGraphicsSceneMouseEvent *event) override;    // 鼠标移动
    void mouseReleaseEvent(QGraphicsSceneMouseEvent *event) override; // 鼠标松开

private:
    bool isDrawing;                 // 记录是否正在画图
    QPointF startPoint;             // 记录鼠标按下的起始坐标
    QGraphicsRectItem *currentRect; // 当前正在画的矩形框
};

#endif // MYSCENE_H