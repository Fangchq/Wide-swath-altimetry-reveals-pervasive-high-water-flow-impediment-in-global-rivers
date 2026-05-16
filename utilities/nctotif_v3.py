import os
import glob
import numpy as np
import rasterio
from rasterio.errors import RasterioIOError
import logging

# 输入和输出目录
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
nc_dir = os.path.join(base_dir, "nc_file")
out_dir = os.path.join(base_dir, "combined")
if not os.path.exists(out_dir):
    os.makedirs(out_dir, exist_ok=True)

existed_tif_files = os.listdir(out_dir) # file names

all_nc_files = sorted(glob.glob(os.path.join(nc_dir, "*.nc")))

# 如果 base_dir 中存在 new.txt，则只保留文件名包含 new.txt 中任一行内容的 nc 文件
new_txt_path = "new.txt"
use_txt=False
if os.path.exists(new_txt_path):
    print("找到new.txt")
    try:
        with open(new_txt_path, 'r', encoding='utf-8') as f:
            patterns = [line.strip() for line in f if line.strip()]
        if patterns:
            filtered = [nc for nc in all_nc_files if any(pat in os.path.basename(nc) for pat in patterns)]
            all_nc_files = sorted(filtered)
            use_txt=True
            print(f'Found {len(all_nc_files)} nc files in {nc_dir} filtered by {new_txt_path}')
        else:
            print(f'new.txt 存在但没有有效内容，使用全部 {len(all_nc_files)} 个 nc 文件')
    except Exception as e:
        print(f'读取 {new_txt_path} 时出错: {e}，使用全部 {len(all_nc_files)} 个 nc 文件')
else:
    print("没有找到new.txt")
    print(f'Find {len(all_nc_files)} nc files in {nc_dir}')

start_process_idx = int(input('Enter the start index of the nc files to process: '))
end_process_idx = int(input('Enter the end index of the nc files to process: '))

if start_process_idx >= end_process_idx:
    raise ValueError('Start index must be less than end index')
if start_process_idx < 0 or end_process_idx > len(all_nc_files):
    raise ValueError('Start index and end index must be within the range of the nc files')

processed_nc_files = all_nc_files[start_process_idx:end_process_idx] #0-1000, 1000-2000

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f"nctotif_{start_process_idx}_{end_process_idx}.log", mode='w'),
        logging.StreamHandler()
    ]
)

# 需要处理的变量名称
var_names = {
    'water_area': 'water_area',   # 用于波段1
    'cross_track': 'cross_track', # 用于波段2
    'sig0': 'sig0',               # 用于波段3，后面会转换为 dB
    'wse': 'wse',                 # 用于波段4
    'ice_dyn_flag': 'ice_dyn_flag',# 用于波段5
    'ice_clim_flag': 'ice_clim_flag',# 用于波段6
    'wse_qual':'wse_qual',#用于波段7
    'wse_qual_bitwise':'wse_qual_bitwise',#用于波段8
    'sig0_qual':'sig0_qual',# 用于波段9
    'water_area_qual':'water_area_qual'#用于波段 10
}

# 遍历所有 .nc 文件
for nc_path in processed_nc_files:
    fname = os.path.splitext(os.path.basename(nc_path))[0]
    out_filename = f"{fname}_combed.tif"
    out_path = os.path.join(out_dir, out_filename)
    # 如果存在输出且没有指定 new.txt 过滤（use_txt False），则跳过；如果 use_txt True 则强制重处理
    if out_filename in existed_tif_files and not use_txt:
        logging.info(f"Skipping {nc_path}, output tif already exists")
        continue
    elif out_filename in existed_tif_files and use_txt:
        logging.info(f"Output {out_filename} exists but use_txt=True → reprocessing {nc_path}")

    logging.info(f"Processing {nc_path} → {out_path}")

    # 先尝试打开各子数据集，读取数据和 georef 信息
    arrays = {}
    transform = None
    crs = None
    profile = None

    # rasterio 打开 NetCDF 子数据集的路径格式为： "NETCDF:<path_to_nc>:<variable_name>"
    success = True
    for i, (key, varname) in enumerate(var_names.items(), start=1):
        subdataset_path = f'NETCDF:"{nc_path}":{varname}'
        try:
            with rasterio.open(subdataset_path) as src:
                arr = src.read(1)  # 读取第一波段
                # 记录第一个子数据集的 transform / crs / profile 作为写出时的参考
                if transform is None:
                    transform = src.transform
                    crs = src.crs
                    # 构造输出 profile，稍后再调整 count, dtype 等
                    profile = src.profile.copy()
                else:
                    # 检查后续子数据集 shape 是否一致
                    if (src.width != profile['width'] or src.height != profile['height']):
                        logging.warning(f"  WARNING: 子数据集 {varname} 的尺寸与第一个子数据集不一致，可能需要插值或对齐。")
                arrays[key] = arr.astype(np.float32)  # 统一为 float32 以便后续处理
        except RasterioIOError as e:
            logging.error(f"  ERROR: 无法打开子数据集 {varname}，跳过该文件。错误信息: {e}")
            success = False
            break

    if not success:
        continue

    # 对 sig0 做 dB 转换：10 * log10(sig0_linear)
    sig0_arr = arrays.get('sig0')
    # 避免非正值导致 log 问题：先用 np.where 过滤或给接近零的值赋 NaN
    with np.errstate(divide='ignore', invalid='ignore'):
        # 将 <=0 的值设为 NaN，log10 后依然 NaN
        sig0_db = np.where(sig0_arr > 0, 10.0 * np.log10(sig0_arr), np.nan).astype(np.float32)

    sig0_db[sig0_db>100] = np.nan
    arrays['sig0_db'] = sig0_db  # 存入新键

    # 组织波段顺序：1: water_area; 2: cross_track; 3: sig0_db; 4: wse
    band_order = ['water_area', 'cross_track', 'sig0_db', 'wse', 'ice_dyn_flag', 'ice_clim_flag', 'wse_qual','wse_qual_bitwise', 'sig0_qual', 'water_area_qual']
    stack = []
    for key in band_order:
        if key not in arrays:
            logging.error(f"  ERROR: 缺少波段数据 {key}，跳过写出。")
            success = False
            break
        stack.append(arrays[key])
    if not success:
        continue

    # 将 list 转为 numpy 3D 数组：形状 (count, height, width)
    stack_arr = np.stack(stack, axis=0)

    # 准备写出的 profile
    out_profile = profile.copy()
    out_profile.update({
        'driver': 'GTiff',
        'count': len(band_order),
        'dtype': 'float32',
        'compress': 'lzw',
        'tiled': False,
    })

    # 写出 GeoTIFF
    try:
        with rasterio.open(out_path, 'w', **out_profile) as dst:
            dst.write(stack_arr)
            # 可选：设置波段描述
            dst.set_band_description(1, 'water_area')
            dst.set_band_description(2, 'cross_track')
            dst.set_band_description(3, 'sig0_db')
            dst.set_band_description(4, 'wse')
            dst.set_band_description(5, 'ice_dyn_flag')
            dst.set_band_description(6, 'ice_clim_flag')
            dst.set_band_description(7, 'wse_qual')
            dst.set_band_description(8, 'wse_qual_bitwise')
            dst.set_band_description(9, 'sig0_qual')
            dst.set_band_description(10, 'water_area_qual')
        logging.info(f"  → saved.")
    except Exception as e:
        logging.error(f"  ERROR: 写出 GeoTIFF 失败: {e}")
        os.remove(out_path)
