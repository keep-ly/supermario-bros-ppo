"""
测试 TensorBoard 写入功能
"""
import torch
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
import time

def test_tensorboard():
    # 创建测试日志目录
    timestamp = time.strftime("%Y%m%d_%M%S")
    log_dir = Path("test_logs") / f"test_{timestamp}"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"📊 创建日志目录: {log_dir.absolute()}")
    
    # 创建 SummaryWriter
    writer = SummaryWriter(log_dir=str(log_dir))
    
    # 写入一些测试数据
    for i in range(100):
        writer.add_scalar("test/scalar", i * 0.1, i)
        writer.add_scalar("test/sine", torch.sin(torch.tensor(i * 0.1)), i)
    
    # 强制写入
    writer.flush()
    writer.close()
    
    print(f"✅ 测试数据已写入")
    print(f"📁 事件文件位置: {list(log_dir.glob('events*'))}")
    
    # 验证文件大小
    event_file = next(log_dir.glob("events*"), None)
    if event_file:
        size = event_file.stat().st_size
        print(f"📏 事件文件大小: {size} 字节")
        if size > 1000:
            print(f"✅ 文件大小正常")
        else:
            print(f"❌ 文件可能太小，写入可能有问题")
    
    print(f"\n💡 启动 TensorBoard 测试:")
    print(f"   tensorboard --logdir={log_dir.parent}")
    
    return log_dir

if __name__ == "__main__":
    test_tensorboard()