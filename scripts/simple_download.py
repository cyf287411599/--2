#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
简化的数据下载脚本
使用QLib的内置函数直接下载数据
"""

import os
import sys
from pathlib import Path

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from qlib.tests.data import GetData

def main():
    """主函数"""
    print("开始下载QLib数据...")
    
    # 数据存储路径
    target_dir = PROJECT_ROOT / "data" / "qlib_data"
    target_dir.mkdir(parents=True, exist_ok=True)
    
    # 使用QLib内置的GetData类下载数据
    gd = GetData(delete_zip_file=True)
    
    try:
        # 下载中国A股日频数据
        print(f"正在下载数据到: {target_dir}")
        gd.qlib_data(
            name="qlib_data",
            target_dir=str(target_dir),
            version="v2",
            interval="1d",
            region="cn",
            delete_old=True,
            exists_skip=False,
        )
        print("数据下载完成!")
    except Exception as e:
        print(f"数据下载失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
