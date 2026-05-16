import os
import re
from datetime import datetime,timedelta
def Filename2Numbers(path):
    """
    从文件路径中提取前两个纯数字字段。
    返回 (num1, num2)，类型为 int。
    若不足两个数字字段，则返回 None。
    """
    filename = os.path.basename(path)
    filename = os.path.splitext(filename)[0]
    
    # 3. 拆分
    parts = filename.split('_')
    
    # 4. 过滤出全为数字的字段
    numeric_parts = [p for p in parts if p.isdigit()]
    
    # 5. 取前两个数字并转为 int
    if len(numeric_parts) >= 2:
        return int(numeric_parts[0]), int(numeric_parts[1])
    else:
        return None
def Filename2Datetime(path):
    """使用timedelta直接计算平均时间"""
    
    filename = os.path.basename(path)
    filename = os.path.splitext(filename)[0]
    
    # 提取时间字符串
    time_pattern = r'(\d{8}T\d{6})'
    time_matches = re.findall(time_pattern, filename)
    
    if len(time_matches) != 2:
        raise ValueError(f"Expected 2 time strings in filename, found {len(time_matches)}")

    start_datetime = datetime.strptime(time_matches[0], '%Y%m%dT%H%M%S')
    end_datetime = datetime.strptime(time_matches[1], '%Y%m%dT%H%M%S')
    time_diff = end_datetime - start_datetime
    return start_datetime # start time
def Dist2Q(dist):
    """
    根据星下点距离, 估计每个轨道的先验质量
    如果距离过近/过远，那么认为质量不好
    """
    if dist<10000:
        return 0
    if dist<30000:
        return 1.05-1050/(dist-9000)
    if dist<50000:
        return 1
    return 1.05-1050/(71000-dist)
