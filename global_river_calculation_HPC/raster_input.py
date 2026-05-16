import os
import tempfile
from abc import ABC, abstractmethod
from typing import Tuple, Dict, Any

import numpy as np
import geopandas as gpd
import rasterio
from rasterio.mask import mask
from affine import Affine
# from osgeo import gdal # 用于 NetCDF 文件处理

# --- 1. 定义抽象基类 ---
class BaseClipper(ABC):
    """
    抽象基类，定义了裁剪地理空间数据的通用接口。
    所有子类必须实现 clip_data 方法。
    """

    @abstractmethod
    def clip_data(self, base_file_path: str, logical_varname: str, study_polygon: gpd.GeoDataFrame) -> Tuple[np.ndarray, Affine, Dict]:
        """
        抽象方法：裁剪地理空间数据。
        子类必须实现此方法，根据其特定的数据源和裁剪逻辑定义输入参数。

        返回:
            Tuple[np.ndarray, Affine, Dict]:
                - clipped_image_array: 裁剪后的图像数组 (通常是单波段)
                - transform: 裁剪后图像的仿射变换矩阵
                - metadata_dict: 裁剪后图像的元数据字典
        """
        pass
class TiffClipper(BaseClipper):
    """
    负责从 GeoTIFF 文件中裁剪数据的辅助类。
    它根据逻辑变量名和基路径构建实际的TIF文件路径。
    """
    # # 内部映射，将逻辑变量名映射到TIF文件后缀
    # _VARIABLE_MAPPING = {
    #     "water_area": {"tif_suffix": "_area.tif"},
    #     "cross_track": {"tif_suffix": "_dist.tif"}
    # }
    _BAND_MAPPING = {
        'water_area': 1,   # 用于波段1
        'cross_track': 2, # 用于波段2
        'sig0': 3,               # 用于波段3，后面会转换为 dB
        'wse': 4,                 # 用于波段4
        'ice_dyn_flag': 5,# 用于波段5
        'ice_clim_flag': 6,# 用于波段6
        'wse_qual': 7,
        'sig0_qual': 9,
        'waterarea_qual': 10
    }

    def clip_data(self, base_file_path: str, logical_varname: str, study_polygon: gpd.GeoDataFrame) -> Tuple[np.ndarray, Affine, Dict]:
        """
        根据逻辑变量名从 GeoTIFF 文件中裁剪数据。

        参数:
            base_file_path (str): TIF 文件的基路径 (例如 'D:/AA/tt.tif')。 #应为nc文件路径
            logical_varname (str): 逻辑变量名 (例如 "water_area", "cross_track")。
            study_polygon (gpd.GeoDataFrame): 用于裁剪的感兴趣区域 (ROI) 的 GeoDataFrame。

        返回:
            Tuple[np.ndarray, Affine, Dict]:
                - out_image[0]: 裁剪后的单波段图像数组。
                - out_transform: 裁剪后图像的仿射变换矩阵。
                - out_meta: 裁剪后图像的元数据字典。

        抛出:
            ValueError: 如果 study_polygon 为空，或 logical_varname 未知。
        """
        if study_polygon.empty:
            raise ValueError("Provided study_polygon GeoDataFrame is empty.")

        # map_info = self._VARIABLE_MAPPING.get(logical_varname)
        # if not map_info:
        #     raise ValueError(f"Unknown logical variable name for TIF clipping: {logical_varname}")

        # # 从基路径构建实际的 TIF 文件路径
        # base_name_without_ext = os.path.splitext(base_file_path)[0]
        # tif_file = base_name_without_ext + map_info["tif_suffix"]
        tif_file = base_file_path
        band_index = self._BAND_MAPPING.get(logical_varname)

        if band_index is None:
            raise ValueError(f"Unknown logical variable name: {logical_varname}")
        
        if not os.path.exists(tif_file):
            raise FileNotFoundError(f"TIF file not found: {tif_file}")

        # print(f"  - [{self.__class__.__name__}] 裁剪 '{logical_varname}' (TIF): {tif_file}")

        with rasterio.open(tif_file) as src:
            src_crs = src.crs
            study_polygon_tr = study_polygon.to_crs(src_crs)
            out_image, out_transform = mask(src, study_polygon_tr.geometry, crop=True, indexes=[band_index])
            out_meta = src.meta.copy()
            out_meta.update({"height": out_image.shape[1],
                             "width": out_image.shape[2],
                             "transform": out_transform})
        
        return out_image[0], out_transform, out_meta

# class NetCDFClipper(BaseClipper):
#     """
#     负责从 NetCDF 文件中提取变量并裁剪数据的辅助类。
#     它根据逻辑变量名映射到NetCDF文件中的实际变量名。
#     """

#     def clip_data(self, base_file_path: str, logical_varname: str, study_polygon: gpd.GeoDataFrame) -> Tuple[np.ndarray, Affine, Dict]:
#         """
#         从 NetCDF 文件中提取变量，生成临时 GeoTIFF，并裁剪到 study_polygon 范围。

#         参数:
#             base_file_path (str): NetCDF 文件的完整路径 (例如 'D:/AA/tt.nc')。
#             logical_varname (str): 逻辑变量名 (例如 "water_area", "cross_track")。
#             study_polygon (gpd.GeoDataFrame): 用于裁剪的感兴趣区域 (ROI) 的 GeoDataFrame。

#         返回:
#             Tuple[np.ndarray, Affine, Dict]:
#                 - out_image[0]: 裁剪后的单波段图像数组。
#                 - out_transform: 裁剪后图像的仿射变换矩阵。
#                 - out_meta: 裁剪后图像的元数据字典。

#         抛出:
#             ValueError: 如果 study_polygon 为空，或 logical_varname 未知。
#         """
#         if study_polygon.empty:
#             raise ValueError("Provided study_polygon GeoDataFrame is empty.")
        

#         if not os.path.exists(base_file_path):
#             raise FileNotFoundError(f"NetCDF file not found: {base_file_path}")

#         # print(f"  - [{self.__class__.__name__}] 裁剪 (NetCDF): {base_file_path} 变量: {logical_varname}")

#         tmp_tif = None
#         try:
#             tmp_tif = tempfile.NamedTemporaryFile(suffix=".tif", delete=False).name
            
#             src_path = f"NETCDF:{base_file_path}:{logical_varname}"
#             gdal.Translate(
#                 destName=tmp_tif,
#                 srcDS=src_path,
#                 format="GTiff",
#                 creationOptions=["COMPRESS=LZW"]
#             )
            
#             with rasterio.open(tmp_tif) as src:
#                 src_crs = src.crs
#                 study_polygon_tr = study_polygon.to_crs(src_crs)
#                 out_image, out_transform = mask(
#                     src, study_polygon_tr.geometry, crop=True
#                 )
#                 out_meta = src.meta.copy()
#                 out_meta.update({
#                     "height": out_image.shape[1],
#                     "width": out_image.shape[2],
#                     "transform": out_transform
#                 })
            
#             return out_image[0], out_transform, out_meta
#         finally:
#             if tmp_tif and os.path.exists(tmp_tif):
#                 os.remove(tmp_tif)
                # print(f"临时文件已删除: {tmp_tif}") # 调试信息