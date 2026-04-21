本项目感知模型基于 Ultralytics YOLOv8（版本 8.3.16）训练
loss.py 和 tasks.py 是感知模型损失函数相关代码  compute_Alpha.py用于计算对数平滑权重值，并将结果写入tasks.py使得模型能引入对数平滑权重策略
main.py是核心算法文件
weights中是训练好的感知模型
images内有部分根据建餐盘模配对的图像
