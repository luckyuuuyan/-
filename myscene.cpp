#include "myscene.h"
#include <QPen>
#include <QTransform>

MyScene::MyScene(QObject *parent) : QGraphicsScene(parent), isDrawing(false), currentRect(nullptr)
{
}

void MyScene::mousePressEvent(QGraphicsSceneMouseEvent *event)
{
    // 左键按下时先判断是否点中了已有标注框；点中则交给 Qt 处理选择/拖动，否则开始绘制新框。
    if (event->button() == Qt::LeftButton) {
        QGraphicsItem *hitItem = itemAt(event->scenePos(), QTransform());
        while (hitItem && !(hitItem->flags() & QGraphicsItem::ItemIsSelectable)) {
            hitItem = hitItem->parentItem();
        }
        if (hitItem) {
            isDrawing = false;
            currentRect = nullptr;
            QGraphicsScene::mousePressEvent(event);
            return;
        }

        isDrawing = true;
        startPoint = event->scenePos(); // 记录起点坐标

        currentRect = new QGraphicsRectItem();
        currentRect->setPen(QPen(Qt::red, 2)); // 设置红色的画笔，粗细为 2
        addItem(currentRect); // 把框加到屏幕上
    }
    QGraphicsScene::mousePressEvent(event);
}

void MyScene::mouseMoveEvent(QGraphicsSceneMouseEvent *event)
{
    // 拖拽过程中实时更新矩形，并用 qMin/qAbs 支持从任意方向框选。
    if (isDrawing && currentRect) {
        QPointF endPoint = event->scenePos(); // 获取鼠标当前位置

        // 计算左上角坐标和宽高（防止反向拖拽报错）
        qreal x = qMin(startPoint.x(), endPoint.x());
        qreal y = qMin(startPoint.y(), endPoint.y());
        qreal w = qAbs(startPoint.x() - endPoint.x());
        qreal h = qAbs(startPoint.y() - endPoint.y());

        currentRect->setRect(x, y, w, h); // 动态改变框的大小
    }
    QGraphicsScene::mouseMoveEvent(event);
}

void MyScene::mouseReleaseEvent(QGraphicsSceneMouseEvent *event)
{
    if (event->button() == Qt::LeftButton && isDrawing) {
        isDrawing = false;

        if (currentRect != nullptr) {
            QRectF sceneRect = currentRect->rect().normalized();

            if (sceneRect.width() < 3 || sceneRect.height() < 3) {
                removeItem(currentRect);
                delete currentRect;
            } else {
                // 关键修改：统一坐标体系
                // item 的 pos 表示场景左上角
                // item 的 rect 只表示局部宽高
                currentRect->setPos(sceneRect.topLeft());
                currentRect->setRect(0, 0, sceneRect.width(), sceneRect.height());

                emit boxDrawn(currentRect);
            }

            currentRect = nullptr;
        }

        emit annotationInteractionFinished();
        return;
    }

    // 如果不是正在画框，说明可能是在选择/移动已有框
    QGraphicsScene::mouseReleaseEvent(event);

    if (event->button() == Qt::LeftButton) {
        emit annotationInteractionFinished();
    }
}
