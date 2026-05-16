# main_processor.py
import os
from abc import ABC, abstractmethod
from typing import Tuple, Dict, Any

import numpy as np
import geopandas as gpd
from affine import Affine
import re

# 从 raster_input.py 导入 BaseClipper 及其具体实现
from raster_input import BaseClipper, TiffClipper
from typing import Optional
# --- 1. 定义 RasterMask 基类 ---
class RasterMaskBase(ABC):
    """
    抽象基类，定义了从地理空间数据生成候选像元掩膜的通用接口。
    所有子类必须实现 process_mask 方法。
    """

    @abstractmethod
    def process_mask(self, base_path: str, bound_shp: gpd.GeoDataFrame, target_reach_id: Any, RasterInput: BaseClipper) -> Tuple[Dict[str, np.ndarray], Affine, Dict, np.ndarray]:
        """
        抽象方法：根据特定的数据源裁剪 'water_area' 和 'cross_track' 数据，
        并生成候选像元掩膜。

        参数:
            base_path (str): 基文件路径。
                             对于 TiffDerivedMasker，这是相关的 NetCDF 文件路径，用于派生 TIF 文件路径。
                             对于 NetCDFInternalMasker，这是 NetCDF 文件的完整路径。
            bound_shp (str): 包含感兴趣区域 (ROI) 的矢量文件的路径 (例如 shapefile)。
            target_reach_id (Any): 用于从 bound_shp 中选择特定 ROI 的 'reach_id' 值。

        返回:
            Tuple[Dict[str, np.ndarray], Affine, Dict, np.ndarray]:
                - clipped_arrays: 包含 'water_area' 和 'cross_track' 裁剪后数组的字典。
                - water_transform: 'water_area' 裁剪后数据的仿射变换矩阵。
                - meta: 'water_area' 裁剪后数据的元数据字典。
                - candidate_mask_uint8: 筛选后的候选像元掩膜 (0/1 的 np.uint8 数组)。
        """
        pass

# --- 2. 实现 TiffDerivedMasker 子类 ---


class DefaultMasker(RasterMaskBase):
    """
    RasterMask 的具体实现，用于从与 NC 文件路径相关的 TIF 文件中获取数据。
    它使用 TiffClipper 进行裁剪。
    """

    def process_mask(self, base_path: str, bound_shp: gpd.GeoDataFrame, target_reach_id: Any, clipper: Optional[BaseClipper] = None) -> Tuple[Dict[str, np.ndarray], Affine, Dict, np.ndarray]:
        """
        从与 NC 文件路径相关的 TIF 文件中裁剪 'water_area' 和 'cross_track' 数据，
        并根据条件筛选候选像元。
        """
        # print(f"\n[{self.__class__.__name__}] 正在处理数据 (NC 基路径: {base_path}, ROI: {bound_shp}, reach_id={target_reach_id})")

        # 1. 加载并筛选研究区域多边形
        # study_polygon = gpd.read_file(bound_shp)
        # study_polygon = study_polygon[study_polygon["reach_id"] == target_reach_id]
        # if study_polygon.empty:
        #     raise ValueError(f"No feature found with reach_id={target_reach_id} in {bound_shp}")
        study_polygon = bound_shp #只包含target_reach_id的 buffer polygon数据
        # 2. 如果没有提供 clipper 参数，则默认实例化 TiffClipper
        if clipper is None:
            clipper = TiffClipper()

        # 3. 使用 TiffClipper 裁剪数据
        # base_path (NC 文件路径) 和 logical_varname 传递给 TiffClipper
        try:
            water_arr, water_transform, meta = clipper.clip_data(base_path, "water_area", study_polygon)
        except:
            # 说明reach和栅格没有交集
            return None, None, None, None
        dist_arr, _, _ = clipper.clip_data(base_path, "cross_track", study_polygon)
        dist_arr=np.abs(dist_arr)

        sig0_arr, _, _ = clipper.clip_data(base_path, "sig0", study_polygon) # dB
        wse_arr, _, _ = clipper.clip_data(base_path, "wse", study_polygon) # m
        sig0_qual, _, _ = clipper.clip_data(base_path, "sig0_qual", study_polygon)
        waterarea_qual, _, _ = clipper.clip_data(base_path, "waterarea_qual", study_polygon)

        file_name = os.path.basename(base_path)
        pattern = r'_P\w+_\w+_'
        file_version_character = re.search(pattern, file_name)[0]
        grant_version = file_version_character[1:4] # PIC

        if grant_version == 'PIC':
            area_qual_threshold = 2
        else:
            area_qual_threshold = 3

        # 4. 检查裁剪结果
        if water_arr is None or dist_arr is None:
            raise RuntimeError("Failed to clip both 'water_area' and 'cross_track' data.")
        
        if water_arr.shape != dist_arr.shape:
            raise ValueError(f"Clipped 'water_area' shape {water_arr.shape} and 'cross_track' shape {dist_arr.shape} do not match.")

        # 5. 筛选候选像元
        candidate_mask = (
            (dist_arr >= 10000) & (dist_arr <= 62000) &
            (water_arr >= 1500) & (water_arr <= 50000) & 
            (sig0_arr > 8) & (sig0_arr < 35) &
            (wse_arr > -100) & (wse_arr < 10000) &
            (waterarea_qual < area_qual_threshold)
        )
        if np.sum(candidate_mask)<10:
            return None, None, None, None # 几乎没有符合要求的
        clipped_arrays = {"water_area": water_arr, "cross_track": dist_arr}
        return clipped_arrays, water_transform, meta, candidate_mask.astype(np.uint8)
