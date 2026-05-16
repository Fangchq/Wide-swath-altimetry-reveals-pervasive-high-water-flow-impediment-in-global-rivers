import os
import gc
import time
import datetime
import numpy as np
import pandas as pd
import geopandas as gpd
import xarray as xr
import rasterio
import pyproj
import statsmodels.api as sm
import logging
from scipy import stats
from scipy.stats import pearsonr,spearmanr
import warnings
import rioxarray as rxr
from rasterio.enums import Resampling
import re
import netCDF4 as nc
warnings.filterwarnings("ignore")

from shapely.geometry import Point, LineString, Polygon, box
from scipy.ndimage import gaussian_filter
from sklearn.linear_model import RANSACRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from raster_process import GetReachWidth
from scipy.optimize import curve_fit

def setup_worker_logging(saved_path):
    """Configures logging for each worker process."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(processName)s - %(levelname)s - %(message)s',
        filename=saved_path,
        filemode='a',
    )

def calc_nse(y_obs, y_sim):
    """计算Nash-Sutcliffe效率系数"""
    y_obs_mean = y_obs.mean()
    sum1 = ((y_obs - y_sim) ** 2).sum()
    sum2 = ((y_obs - y_obs_mean) ** 2).sum()
    nse = 1 - sum1 / sum2 if sum2 != 0 else np.nan
    return nse


def calc_r2(y_obs, y_sim):
    """计算相关系数（R²）"""
    y_obs_mean = y_obs.mean()
    y_sim_mean = y_sim.mean()
    
    numerator = ((y_sim - y_sim_mean) * (y_obs - y_obs_mean)).sum()
    denominator = np.sqrt(((y_sim - y_sim_mean) ** 2).sum() * ((y_obs - y_obs_mean) ** 2).sum())
    
    r2 = (numerator / denominator) ** 2 if denominator != 0 else np.nan
    return r2


def calc_rmse(y_obs, y_sim):
    """计算均方根误差"""
    rmse = np.sqrt(((y_sim - y_obs) ** 2).mean())
    return rmse


def calc_pbias(y_obs, y_sim):
    """计算百分比偏差"""
    sum1 = (y_sim - y_obs).sum()
    sum2 = y_obs.sum()
    pbias = 100 * (sum1 / sum2) if sum2 != 0 else np.nan
    return pbias


def get_file_path_list(path, filetype):
    """递归获取指定路径下所有指定类型的文件"""
    path_list = []
    for root, dirs, files in os.walk(path):
        for file in files:
            if file.endswith(filetype):
                path_list.append(os.path.join(root, file))
    return path_list

def mad_filtering(arr, time_num):
    arr = np.array(arr)
    m = np.median(arr)
    mad = np.median(np.abs(arr - m))

    arr[np.abs(arr - m) > mad*time_num] = np.nan
    return arr.tolist() #list

def get_utm_crs(lon, lat):
    zone = int((lon+180)//6) + 1
    is_north = lat>=0
    return pyproj.CRS.from_dict(
        {'proj': 'utm',
         'zone': zone,
         'datum': 'WGS84',
         **({'north': True} if is_north else {'south': True})}
    )

def create_points_along_line(line_geom, line_shp_projected, interval):
    # line_geom是投影后line_shp_projected的geometry
    points = []
    distances = []
    reach_ids =[]
    current_distance = interval/2+5
    total_length = line_geom.length

    while current_distance < total_length-interval/2:
        point = line_geom.interpolate(current_distance)
        points.append(point)
        distances.append(current_distance)
        reach_ids.append(line_shp_projected.at[0, 'reach_id'])
        current_distance += interval
        
    return gpd.GeoDataFrame({'reach_id': reach_ids,
                            'distance':distances,
                             'geometry':points,},
                             crs = line_shp_projected.crs)#m坐标系下

def get_wse_at_points(points_gdf_m, line_shp_projected, line_buffer_projected, 
                      wse_masked, ds_utm, mask, interval, buffer_dist, reach_slope):#输入的都是新坐标系的
    #在utm下进行计算, m坐标系
    height, width = wse_masked.shape# wse_masked是ndarray
    # 将栅格数据的坐标系转换到utm
    transform_utm = ds_utm.rio.transform()

    results = []
    for idx, point_row in points_gdf_m.iterrows():
        point = point_row.geometry
        distance = point_row.distance

        # 获取线上该点的方向（切线方向）
        line_geom = line_shp_projected.iloc[0].geometry#gpd->geometry
        next_point = line_geom.interpolate(distance+interval/2)
        prev_point = line_geom.interpolate(distance-interval/2)

        if distance+interval/2 < line_geom.length:
            direction_vector = np.array([next_point.x - point.x, next_point.y - point.y])
        else:
            direction_vector = np.array([point.x - prev_point.x, point.y - prev_point.y])
        # 单位化方向向量
        direction_vector = direction_vector/np.linalg.norm(direction_vector)
        # 计算垂直方向向量（顺时针旋转90度）
        perpendicular_vector = np.array([-direction_vector[1], direction_vector[0]])

        extend_length = buffer_dist+300
        p1 = Point(next_point.x + perpendicular_vector[0]*extend_length,
                   next_point.y + perpendicular_vector[1]*extend_length)
        p2 = Point(next_point.x - perpendicular_vector[0]*extend_length,
                   next_point.y - perpendicular_vector[1]*extend_length)
        cross_line_next = LineString([p1,p2])
        p3 = Point(prev_point.x + perpendicular_vector[0]*extend_length,
                   prev_point.y + perpendicular_vector[1]*extend_length)
        p4 = Point(prev_point.x - perpendicular_vector[0]*extend_length,
                   prev_point.y - perpendicular_vector[1]*extend_length)
        cross_line_prev = LineString([p3,p4])
        # 获取垂直线与buffer的交线
        prev_intersections = cross_line_prev.intersection(line_buffer_projected.iloc[0])
        next_intersections = cross_line_next.intersection(line_buffer_projected.iloc[0])

        #检查交点
        if prev_intersections.geom_type == 'LineString':
            prev_points = [Point(prev_intersections.coords[0]), Point(prev_intersections.coords[-1])]
        else:
            results.append(np.nan)
            continue

        if next_intersections.geom_type == 'LineString':
            next_points = [Point(next_intersections.coords[0]), Point(next_intersections.coords[-1])]
        else:
            results.append(np.nan)
            continue

        search_polygon = Polygon([
            prev_points[0], prev_points[1],
            next_points[1], next_points[0],
        ])
        if search_polygon.is_empty:
            results.append(np.nan)
            continue

        # 将搜索区域转换为栅格索引
        bounds = search_polygon.bounds#新坐标系
        rows, cols = rasterio.transform.rowcol(transform_utm,
                                               [bounds[0], bounds[2]],
                                               [bounds[1], bounds[3]])
        min_row, max_row = min(rows), max(rows)
        min_col, max_col = min(cols), max(cols)
        min_row = max(0, min_row)
        min_col = max(0, min_col)
        max_row = min(height-1, max_row)
        max_col = min(width-1, max_col)

        # 提取相交区域内的水位值
        wse_values = []
        coords = []
        for r in range(min_row, max_row+1):
            for c in range(min_col, max_col+1):
                pixel_x, pixel_y = rasterio.transform.xy(transform_utm,
                                                         r, c, offset='center')
                pixel_point = Point(pixel_x, pixel_y)

                if (search_polygon.contains(pixel_point)) & (mask[r, c]) & (not np.isnan(wse_masked[r, c])):
                    wse_values.append(wse_masked[r, c])
                    coords.append([pixel_x, pixel_y])
                  
        #MAD法
        if len(wse_values) > 3:#interval=1000 m
            wse_values = np.array(wse_values)
            m = np.median(wse_values)
            mad = np.median(np.abs(wse_values - m))

            filtered = wse_values[np.abs(wse_values - m) <= mad*3]
            if len(filtered) >= 3:
                results.append(np.nanmedian(filtered))
            else:
                results.append(np.nan)
        else:
            results.append(np.nan)
        ''' 
        #简单std
        if len(wse_values) > 3:#interval=1000 m
            wse_std = np.nanstd(wse_values)
            reach_slope = max(reach_slope, 0.1)#cm/km
            std_criter = max(wse_std*1.1, reach_slope*interval/1000/100*2)#m
            
            if wse_std<std_criter:
                results.append(np.nanmedian(wse_values))
            else:
                results.append(np.nan)
        else:
            results.append(np.nan)

        #RANSAC通过二次曲面拟合观测点，识别突变点
        if len(wse_values) >= 6:#at least 6 points
            coords = np.array(coords)
            wse_values = np.array(wse_values)

            wse_std = np.nanstd(wse_values)
            reach_slope = max(reach_slope, 0.1)#cm/km
            std_criter = max(wse_std*1.1, reach_slope*interval/1000/100*2)#m

            model = make_pipeline(
                PolynomialFeatures(2),
                RANSACRegressor(
                    residual_threshold=std_criter,
                    max_trials=200,
                    min_samples=6,
                    stop_n_inliers=max(int(0.6 * len(wse_values)), 6),
                )
            )
            try:
                model.fit(coords, wse_values)
                inlier_mask = model.named_steps['ransacregressor'].inlier_mask_
                inliers = wse_values[inlier_mask]
                if len(inliers) >= 3:
                    results.append(np.nanmedian(inliers))
                else:
                    results.append(np.nan)
            except ValueError:
                results.append(np.nan)
        else:
            results.append(np.nan)
        '''
    results = mad_filtering(results, 2)
    points_gdf_m['wse'] = results
    return points_gdf_m

def filter_on_reach(df_reach, mode='wse'):
    """
    假定一 不会出现连续的两个异常水位
    假定二 相邻的point不会同时出现异常水位
    df_reach:         ->datetime,还有两个其他字段
    |
    distance
    """
    date_columns = [c for c in df_reach.columns if isinstance(c, datetime.datetime)]
    other_columns = [c for c in df_reach.columns if c not in date_columns]
    df_processing = df_reach.copy()

    df_processing = df_processing[date_columns]
    fluc_df = df_processing.apply(lambda row: np.nanpercentile(row, 90)-np.nanpercentile(row, 10), axis=1)#wse fluctuation for each point

    checked_date=[[] for _ in range(len(df_processing))]

    while 1:
        cur_df_index = None
        cur_df_date = None
        cur_df_date_id = None
        max_fluc=-1
        cur_wse=None
        for pos, (_, row_value) in enumerate(df_processing.iterrows()):
            valid_wse = []#非nan
            temp_id = 0
            for date_id in range(len(date_columns)):
                temp_wse = row_value.iloc[date_id]
                if np.isnan(temp_wse):
                    continue
                if date_columns[date_id] in checked_date[pos]:
                    continue

                if temp_id == 0:
                    valid_wse.append(temp_wse)
                    temp_id+=1
                else:
                    f_wsechange = np.abs(temp_wse-valid_wse[temp_id-1])
                    valid_wse.append(temp_wse)
                    temp_id+=1
                    
                    if f_wsechange<fluc_df.iloc[pos]*0.3:
                        continue

                    if f_wsechange>max_fluc:
                        max_fluc = f_wsechange
                        cur_df_date_id = date_id
                        cur_df_date = date_columns[date_id]
                        cur_df_index = pos
                        cur_wse = temp_wse

        if cur_wse is None:
            break
        
        long_start=cur_df_date-datetime.timedelta(days=22)
        #long_end=cur_df_date+datetime.timedelta(days=22)
        short_start=cur_df_date-datetime.timedelta(hours=12)
        short_end=cur_df_date+datetime.timedelta(hours=12)
        other_diff=[]
        other_values=[]
        check_diff=None
        for pos, (_, row_value) in enumerate(df_processing.iterrows()):
            long_index = (row_value.index>=long_start) & (row_value.index<short_start)
            short_index = (row_value.index>=short_start) & (row_value.index<=short_end)
            long_wses = row_value[long_index]
            short_wses = row_value[short_index]
            if (~pd.isna(long_wses)).sum() >= 2 and (~pd.isna(short_wses)).sum() > 0:
                diff = np.abs(np.nanmedian(long_wses)-np.nanmedian(short_wses))

                if pos == cur_df_index:
                    check_diff=diff
                else:
                    other_diff.append(diff)
                    other_values.extend(short_wses)
        
        if check_diff is not None and len(other_diff)>0:
            if mode=='wse':
                if check_diff>np.median(other_diff)*2 and check_diff>fluc_df.iloc[cur_df_index]*0.3:
                    df_processing.at[df_processing.index[cur_df_index], cur_df_date] = np.nan
            else:
                if check_diff>np.median(other_diff)*2 and check_diff>fluc_df.iloc[cur_df_index]*0.5:
                    #df_processing.at[df_processing.index[cur_df_index], cur_df_date] = np.nan
                    df_processing.at[df_processing.index[cur_df_index], cur_df_date] = np.nanmedian(other_values)
                    '''
                    row_value = df_processing.iloc[cur_df_index]
                    #Linear interpolation
                    #print(cur_df_date)
                    row_value.index = pd.to_datetime(row_value.index)
                    row_interp = row_value.interpolate(
                        method='time',
                        limit_direction = 'both'
                    )
                
                    df_processing.at[df_processing.index[cur_df_index], cur_df_date] = row_interp[cur_df_date]
                    '''
        checked_date[cur_df_index].append(cur_df_date)

    return pd.concat([df_reach[other_columns], df_processing[date_columns]], axis=1)

def wse_profile_smoothing(df, window_len):
    #df 只带日期
    from scipy.signal import savgol_filter
    smoothed_df = df.copy()
    '''
    for col in df.columns:
        series = df[col].copy()
        col_month = col.month
        col_month_idx = col_month - 1

        reference_wse = month_wse[col_month_idx]
        if pd.isna(reference_wse):
            #reference_wse = reach_dem
            reference_wse = series.median()
        
        zcores = (series-reference_wse).abs()/series.std()
        series[zcores>3] = np.nan
        smoothed_df[col] = series
    '''
    for col in smoothed_df.columns:
        series = smoothed_df[col]
        mask = ~series.isna()
        groups = (mask != (mask.shift())).cumsum()
        for _, group in series.groupby(groups):
            if group.isna().all():
                continue

            if len(group) < window_len:
                smoothed_values = group.values
            else:
                smoothed_values = savgol_filter(group.values, window_length=window_len, polyorder=2)
            smoothed_df.loc[group.index, col] = smoothed_values
    
    return smoothed_df

def update_iceflag_main(nc_iceflags, target_reachid, nc_reachids, target_reach_lat):
    # some special example: target_iceflag=-9999
    target_idx = np.where(nc_reachids == target_reachid)[0][0]
    target_iceflag = nc_iceflags[:, target_idx].filled() # list array
    target_iceflag[-1] = target_iceflag[-2]#第366天

    update_iceflag = target_iceflag.copy() # np.array
    if np.any((update_iceflag<0) | (update_iceflag>10)): # bad values
        if np.abs(target_reach_lat) < 35:
            update_iceflag[:] = 0
        else:
            emp_iceflag = np.zeros_like(update_iceflag)
            days = np.arange(len(update_iceflag))
            if target_reach_lat > 0:
                # North hemisphere
                if target_reach_lat<45:
                    ice_day = (days < 40) | (days > 340)
                else:
                    ice_day = (days < 90) | (days > 320)
            else:
                if target_reach_lat>-45:
                    ice_day = (days < 170) & (days > 220)
                else:
                    ice_day = (days > 150) & (days < 260)
            
            emp_iceflag[ice_day] = 2
            update_iceflag = emp_iceflag
        return update_iceflag

    ones_indices = np.where(target_iceflag == 1)[0]
    start_indices, end_indices = [], []
    if len(ones_indices) > 0:
        # 添加第一个出现的1的位置
        start_indices.append(ones_indices[0])
        
        # 检查后续位置，如果不连续就添加为新的起始位置
        for i in range(1, len(ones_indices)):
            if ones_indices[i] != ones_indices[i-1] + 1:
                start_indices.append(ones_indices[i])
                end_indices.append(ones_indices[i-1])
        
        end_indices.append(ones_indices[-1])  # 添加最后一个1的位置

    if len(start_indices) == 1:
        ones_length = end_indices[0] - start_indices[0] + 1
        update_iceflag[start_indices[0]+ones_length//4: end_indices[0]+1-ones_length//4] = 2

    if len(start_indices) > 1:
        for start, end in zip(start_indices, end_indices):
            ones_length = end - start + 1

            if start > 0 and end < len(target_iceflag) - 1:
                if target_iceflag[start-1] == 0 and target_iceflag[end+1] == 0:
                    update_iceflag[start+ones_length//4: end+1-ones_length//4] = 2
                elif target_iceflag[start-1] == 0 and target_iceflag[end+1] == 2:
                    update_iceflag[start+ones_length//2: end+1] = 2
                elif target_iceflag[start-1] == 2 and target_iceflag[end+1] == 0:
                    update_iceflag[start: end+1-ones_length//2] = 2
                else:
                    update_iceflag[start: end+1] = 2
            else:
                #[1,2,1,0, 1,2,1,1,1]
                #[1,2,1,0, 1,2,2,2,2]
                #[1,2,1,0, 1,0,0,0,0]
                #[1,1,1,0,1,2,1,1,1,1,1]
                #[1,1,1,1,1,1,0,1,2,2,1]
                if start == 0:
                    if target_iceflag[::-1][np.where(target_iceflag[::-1]!=1)[0][0]] == 0 and target_iceflag[end+1] == 0:
                        ones_length = end+len(target_iceflag)- np.where(target_iceflag!=1)[0][-1]
                        update_iceflag[np.where(target_iceflag!=1)[0][-1]+1+ones_length//4: np.where(target_iceflag!=1)[0][-1]+1+int(ones_length*3/4)] = 2
                        update_iceflag[max(end-int(ones_length*3/4), 0): max(end-ones_length//4, 0)] = 2
                    elif target_iceflag[::-1][np.where(target_iceflag[::-1]!=1)[0][0]] == 0 and target_iceflag[end+1] == 2:
                        ones_length = end+len(target_iceflag)- np.where(target_iceflag!=1)[0][-1]
                        update_iceflag[np.where(target_iceflag!=1)[0][-1]+1+ones_length//2:] = 2
                        update_iceflag[max(end-ones_length//2, 0): end+1] = 2
                    elif target_iceflag[::-1][np.where(target_iceflag[::-1]!=1)[0][0]] == 2 and target_iceflag[end+1] == 0:
                        ones_length = end+len(target_iceflag)- np.where(target_iceflag!=1)[0][-1]
                        update_iceflag[np.where(target_iceflag!=1)[0][-1]+1: np.where(target_iceflag!=1)[0][-1]+1+ones_length//2] = 2
                        update_iceflag[: max(end-ones_length//2, 0)] = 2
                    else:
                        update_iceflag[np.where(target_iceflag!=1)[0][-1]+1:] = 2
                        update_iceflag[:end+1] = 2
                elif end == len(target_iceflag) - 1:
                    if target_iceflag[0] != 1:#[2,1,1,0,0,1,1,1]
                        if target_iceflag[start-1] == 0 and target_iceflag[0] == 0:
                            ones_length=len(target_iceflag)-start
                            update_iceflag[start+ones_length//4: start+int(ones_length*3/4)] = 2
                        elif target_iceflag[start-1] == 0 and target_iceflag[0] == 2:
                            ones_length=len(target_iceflag)-start
                            update_iceflag[start+ones_length//2:] = 2
                        elif target_iceflag[start-1] == 2 and target_iceflag[0] == 0:
                            ones_length=len(target_iceflag)-start
                            update_iceflag[start: start+ones_length//2] = 2
                        else:
                            update_iceflag[start:] = 2

    '''
    print('Target_iceflag:', target_iceflag)
    print("Start indices of 1s:", start_indices)
    print("End indices of 1s:", end_indices)
    print('Update_iceflag:', update_iceflag)
    '''
    return update_iceflag

def process_reach(args):
    # 处理单个河段的核心函数
    id_row, selected_reach, constant_params, wet_season_path = args
    wet_season_ds = xr.open_dataset(wet_season_path)
    wet_season_ds['lon'] = [item - 360 if item > 180 else item for item in wet_season_ds['lon'].values]    

    interval = constant_params['interval']
    # file_tracks = constant_params['file_tracks']
    unique_files = constant_params['unique_files']
    # nc_iceflags = constant_params['nc_iceflags']
    # nc_reachids = constant_params['nc_reachids']
    log_saved_path = constant_params['log_saved_path']
    use_width_mask = constant_params['use_width_mask']

    file_tracks = [int(os.path.basename(file)[42:45]) for file in unique_files]
    # --- Ice flag ---
    SWORD_folder = '../utilities_file/SWORD_database'
    SWORD_files = os.listdir(SWORD_folder)
    SWORD_paths = [os.path.join(SWORD_folder, item) for item in SWORD_files if item.endswith('.nc')]
    nc_reachids = []
    nc_iceflags = []
    for path in SWORD_paths:
        with nc.Dataset(path, 'r') as nc_ds:
            reaches_group = nc_ds.groups['reaches']
            nc_reachids.append(reaches_group.variables['reach_id'][:]) 
            nc_iceflags.append(reaches_group.variables['iceflag'][:]) 
    nc_reachids = np.concatenate(nc_reachids) 
    nc_iceflags = np.concatenate(nc_iceflags, axis=1) 

    setup_worker_logging(log_saved_path)
    months = np.arange(1,13)

    reach_lon = selected_reach['x']#WGS84
    reach_lat = selected_reach['y']
    reach_id = selected_reach['reach_id']
    reach_len = selected_reach['reach_len']
    reach_geometry = selected_reach['geometry']
    reach_width = selected_reach['width']
    reach_dem = selected_reach['wse']
    reach_name = selected_reach['river_name']
    reach_type = selected_reach['type']
    reach_swot_orbit = selected_reach['swot_orbit']
    reach_slope = selected_reach['slope']*1000*100 #m/m -> cm/km

    logging.info(f"【{id_row}-{reach_id}】Starting processing reach")

    #计算干湿季
    lon_idx = np.argmin(np.abs(wet_season_ds['lon'].values - reach_lon))
    lat_idx = np.argmin(np.abs(wet_season_ds['lat'].values - reach_lat))
    start_wet_month = wet_season_ds['start_month'].values[lat_idx, lon_idx]
    end_wet_month = wet_season_ds['end_month'].values[lat_idx, lon_idx]

    if start_wet_month == 1:
        extreme_dry_month = [7, 8, 9, 10, 11]
    elif start_wet_month <= 6:
        extreme_dry_month = months[:start_wet_month-2].tolist() + months[end_wet_month+1:].tolist()
    else:
        extreme_dry_month = months[start_wet_month-7:start_wet_month-2].tolist()

    if start_wet_month <= 8:
        wet_months = np.arange(start_wet_month, end_wet_month+1).tolist()
    else:
        wet_months = months[start_wet_month-1:].tolist() + months[:end_wet_month].tolist()
    
    if reach_swot_orbit:
        reach_swot_orbit = [int(item) for item in reach_swot_orbit.split(' ') if item]
    else:
        reach_swot_orbit = []
    
    buffer_dist = reach_width #m
    if (reach_len <= interval*2) | (len(reach_swot_orbit) == 0) | (reach_width < 50) | (reach_id not in nc_reachids):
        logging.warning(f'【{id_row}-{reach_id}】 Skip, length {reach_len:.2f} m, width {reach_width:.2f} m, no SWOT orbit or too small')
        return None

    logging.info(f'【{id_row}-{reach_id}】Meet the initial criteria, length {reach_len:.2f} m, width {reach_width:.2f} m, SWOT orbit: {reach_swot_orbit}')
    #获取结冰信息
    reach_iceflag = update_iceflag_main(nc_iceflags, reach_id, nc_reachids, reach_lat)#[366]
    
    utm_crs = get_utm_crs(reach_lon, reach_lat)
    #只有1行
    line_shp = gpd.GeoDataFrame({
        'reach_lon': [reach_lon],
        'reach_lat': [reach_lat],
        'reach_id': [reach_id],
        'reach_width': [reach_width],
                                 }, geometry=[reach_geometry], crs='EPSG:4326')
    line_shp_projected = line_shp.to_crs(utm_crs)#utm坐标系
    line_buffer_projected = line_shp_projected.buffer(buffer_dist)#只含geometry的Geoseries
    line_geom = line_shp_projected.iloc[0].geometry
    points_along_line = create_points_along_line(line_geom, line_shp_projected, interval)
    #print(f'Create {len(points_along_line)} points, with {interval}m interval along the reach line: {line_geom.length:.2f}m')
    #get wse for each points
    track_ok = np.isin(file_tracks, reach_swot_orbit)
    files_in_track = np.array(unique_files)[track_ok]#筛选出需要计算的swot文件
    #print(f'Detect {len(files_in_track)} raster files with the SWOT orbit(s) across the reach, strat to process them')

    line_buffer_projected_for_clip = line_shp_projected.buffer(buffer_dist*3)#UTM_crs

    saved_reach_result = {
        'reach_lon': reach_lon,
        'reach_lat': reach_lat,
        'reach_id': reach_id,
        'reach_len': reach_len,
        'reach_width': reach_width,
        'reach_geometry': reach_geometry,
        'reach_dem': reach_dem,
        'river_name': reach_name,
        'reach_slope': reach_slope,# cm/km
        'swot_orbit': reach_swot_orbit,
        'reach_type': reach_type,
        'wet_season': wet_months,
        'dry_season': extreme_dry_month,
        'along_points': points_along_line['geometry'].tolist()
    }
    points_along_line_v2 = points_along_line.copy()

    # calculate river widths
    # river_link_gdf = line_shp_projected.copy()
    # river_link_gdf['geometry'] = line_shp_projected.buffer(buffer_dist/2 + 50) #utm
    # river_bound_gdf = line_shp_projected.copy()
    # river_bound_gdf['geometry'] = line_shp_projected.buffer(buffer_dist*2 + 100) #utm

    file_folder = os.path.dirname(unique_files[0]) # f'../SWOT_raster_file/Raster_L2_VersionC/combined_tif/basin1
    Basin_index = os.path.basename(file_folder) #basin1
    root_folder = os.path.dirname(os.path.dirname(os.path.dirname(file_folder))) # ../SWOT_raster_file
    curve_folder = os.path.join(root_folder, 'curve_result', Basin_index)
    data_folder = os.path.join(root_folder, 'width_result', Basin_index)
    os.makedirs(curve_folder, exist_ok=True)
    os.makedirs(data_folder, exist_ok=True)

    # width_results = GetReachWidth(files_in_track, selected_reach, river_link_gdf, river_bound_gdf, reach_id,
    #                                 curve_folder, data_folder)

    # width_dynamics = pd.DataFrame({'time': pd.to_datetime(width_results['time']),
    #                                 'width': width_results['width']})

    # if len(width_dynamics) == 0:
    #     logging.warning(f'【{id_row}-{reach_id}】 No valid width extracted along the reach.')

    # width_dynamics = width_dynamics.set_index('time').T
    # width_dynamics = width_dynamics.where(width_dynamics >= 20) #nan filling for widths with values < 20, including ice-covered days
    # # we should include observations without ice-cover
    # # width_no_ice_date = [date for date in width_dynamics.columns if reach_iceflag[date.timetuple().tm_yday-1]!=2]
    # # width_dynamics = width_dynamics[width_no_ice_date]

    for tif_path in files_in_track:
        file_name = os.path.basename(tif_path)
        cycle_num = int(file_name[38:41])
        track_num = int(file_name[42:45]) #SWOT_L2_HR_Raster_100m_UTM50R_N_x_x_x_007_228_051F_20231201T125926_20231201T125947_PIC0_01_combed.tif
        tile_num = int(file_name[46:49])
        date_str = file_name[51:66] # 20231201T125926
        date_obj = datetime.datetime.strptime(date_str, "%Y%m%dT%H%M%S")

        pattern = r'_P\w+_\w+_'
        file_version_character = re.search(pattern, file_name)[0] # example: _PIC2_01_
        grant_version = file_version_character[1:4] # PIC

        #ds = xr.open_dataset(tif_path, engine='rasterio')
        # —— 第 1 步：用 Dask 分块打开栅格，不会立刻载入像素
        ds = xr.open_dataset(
            tif_path,
            engine="rasterio",
            decode_coords="all",                  # 如果你后续还要用坐标信息
        )
        
        #将line_buffer_projected投影至与ds相同的坐标系
        #是否和line_buffer_projected相交
        line_buffer_ds_crs = line_buffer_projected.to_crs(ds.rio.crs)#Geoseries
        minx, miny, maxx, maxy = ds.rio.bounds()
        ds_box = box(minx, miny, maxx, maxy)
        if not ds_box.intersects(line_buffer_ds_crs.iloc[0]):
            ds.close()
            continue
        line_buffer_clip_ds_crs = line_buffer_projected_for_clip.to_crs(ds.rio.crs)# ds_crs， geoseries

        retry = 0
        while True:
            try:
            # —— 第 2 步：延迟地重投影，也不会立刻插值计算
                #clip to ROI
                ds_clip = ds.rio.clip(
                    line_buffer_clip_ds_crs.geometry,
                    drop=True,  # 删除不在 ROI 内的像素
                    all_touched=True,  # 包括所有触及的像素
                )#如果内存报错就分块
                ds_utm = ds_clip.rio.reproject(utm_crs)#很重要！！！
                break
            except MemoryError:
                retry += 1
                if retry > 5:
                    logging.critical(f'【{id_row}-{reach_id}】extracting WSE from {tif_path} failed with MemoryError after 5 retries')
                    raise
                log_message = f'【{id_row}-{reach_id}】{file_name} occur MeroryError during reprojection, retry {retry}/5'
                logging.exception(log_message)

                ds.close()
                ds = None
                gc.collect()
                time.sleep(10)
                ds = xr.open_dataset(
                    tif_path,
                    engine="rasterio",
                    decode_coords="all",
                )

        #判断ds_utm是否与line_buffer相交
        # —— 第 3 步：查询边界并裁剪，触发分块计算最小量数据
        minx, miny, maxx, maxy = ds_utm.rio.bounds()
        ds_box = box(minx, miny, maxx, maxy)
        buffer_geom = line_buffer_projected.iloc[0]#geometry

        if not ds_box.intersects(buffer_geom):
            continue
        # —— 第 4 步：当你真正访问 .values 时，Dask 会只对涉及的块做投影计算
        #这些变量都是utm投影系下的！！！
        '''
        sig0_db = ds_utm['band_data'].sel(band=3).values.astype(np.float32)
        cro_dis = np.abs(ds_utm['band_data'].sel(band=2).values.astype(np.float32))
        wse = ds_utm['band_data'].sel(band=4).values.astype(np.float32)
        waterarea = ds_utm['band_data'].sel(band=1).values.astype(np.float32)
        ice_dyn_flag = ds_utm['band_data'].sel(band=5).values.astype(np.float32)
        ice_clim_flag = ds_utm['band_data'].sel(band=6).values.astype(np.float32)
        '''
        da_all = ds_utm['band_data']
        arr = da_all.data.astype(np.float32)
        sig0_db       = arr[3-1]            # 波段 3
        cro_dis       = np.abs(arr[2-1])    # 波段 2
        wse           = arr[4-1]            # 波段 4
        waterarea     = arr[1-1]            # 波段 1
        # ice_dyn_flag  = arr[5-1]            # 波段 5
        # ice_clim_flag = arr[6-1]            # 波段 6
        wse_qual      = arr[7-1]            # 波段 7
        sig0_qual     = arr[9-1]            # 波段 9
        # waterarea_qual= arr[10-1]            # 波段 10

        ## Use the river mask from river width extraction， updated on 2025/12/15
        if use_width_mask:
            river_mask_path = os.path.join(root_folder, 'river_mask', Basin_index, str(reach_id),
                                            os.path.basename(tif_path).replace('.tif', f'_final_mask_{reach_id}.tif'))
            if os.path.exists(river_mask_path):
                river_mask_ds = rxr.open_rasterio(river_mask_path, masked=True)
                river_mask_utm = river_mask_ds.rio.reproject_match(
                    ds_utm,
                    resampling=Resampling.nearest,
                )
                river_mask_data = river_mask_utm.values
                if river_mask_data.ndim == 3:
                    river_mask_data = river_mask_data[0]
                river_mask_data = river_mask_data.astype(np.uint8)

                river_mask_ds.close()
            else:
                river_mask_data = np.zeros(sig0_db.shape, dtype=np.uint8)
        else:
            river_mask_data = np.ones(sig0_db.shape, dtype=np.uint8)
        
        if grant_version == 'PIC':
            mask = (sig0_db>8) & (cro_dis>10000) & (cro_dis<62000) & (sig0_db<35) & (wse>-100) & (wse<10000) & (waterarea<50000) &\
                (waterarea>1500) & (wse_qual<2) & (sig0_qual<3) & (river_mask_data==1)
        else:
            # mask = (sig0_db>8) & (cro_dis>12000) & (cro_dis<63000) & (sig0_db<35) & (wse>-100) & (wse<10000) & (waterarea<50000) &\
            #       (waterarea>1500)
            mask = (sig0_db>8) & (cro_dis>10000) & (cro_dis<62000) & (sig0_db<35) & (wse>-100) & (wse<10000) & (waterarea<50000) &\
                    (waterarea>1500) & (wse_qual<3) & (sig0_qual<3) & (river_mask_data==1)

        # 对mask进行高斯滤波，去除零星噪音
        mask_float = mask.astype(float)
        mask_smooth = gaussian_filter(mask_float, sigma=1.5)
        # 重新二值化
        mask = mask_smooth > 0.5
        #sig0_db_masked = np.where(mask, sig0_db, np.nan)
        wse_masked = np.where(mask, wse, np.nan)
        waterarea_masked = np.where(mask, waterarea, np.nan)
        temp_gdf = get_wse_at_points(points_along_line, line_shp_projected, line_buffer_projected, 
                      wse_masked, ds_utm, mask, interval, buffer_dist, reach_slope)#utm
        
        if (~pd.isna(temp_gdf['wse'])).sum() == 0:
            continue
        #ptemp_gdf各个点的水位、时间
        points_along_line_v2[date_obj] = temp_gdf['wse']
        # water_extent_dynamics[date_obj] = [np.nansum(waterarea_masked)] #m2
    
    points_along_line_v2 = points_along_line_v2.set_index('distance')# 需要赋值回来
    saved_reach_result['points_crs'] = points_along_line_v2.crs

    distance_index = points_along_line_v2.index
    date_columns = [c for c in points_along_line_v2.columns if isinstance(c, datetime.datetime)]
    other_columns = [c for c in points_along_line_v2.columns if c not in date_columns]
    if (len(date_columns) == 0) or (points_along_line_v2[date_columns].isna().all().all()): # all NaN
        logging.warning(f'【{id_row}-{reach_id}】 No valid WSE extracted along the reach, skip it')
        return None
    #####----------------------------------------------------------- # 水位处理 -----------------------------------------------------------
    date_columns = sorted(date_columns) # ascending order
    points_along_line_v2 = points_along_line_v2[other_columns + date_columns]
    ## filter obvious outliers，第一步
    initial_median_wse = points_along_line_v2[date_columns].\
            apply(lambda row: np.nanmedian(row) if row.count() >= 5 else np.nan, axis=1).median()
    initial_wse_fluctuation = points_along_line_v2[date_columns].\
            apply(lambda row: np.nanpercentile(row, 85)-np.nanpercentile(row, 15) if row.count() >= 5 else np.nan, axis=1).median()
    if pd.isna(initial_median_wse):
        initial_median_wse = reach_dem
    if pd.isna(initial_wse_fluctuation):
        initial_wse_fluctuation = 6 #m
    
    for date_column in date_columns:
        selected_column = points_along_line_v2.loc[distance_index, date_column]
        select_ok = (selected_column < initial_median_wse-initial_wse_fluctuation*1.5) | (selected_column > initial_median_wse+initial_wse_fluctuation*1.5)
        points_along_line_v2.loc[select_ok, date_column] = np.nan

    wse_df = points_along_line_v2.copy()
    wse_df_v2 = wse_df[date_columns]#只保留水位信息, columns only contain datetime objects
    wse_df_v2 = wse_profile_smoothing(wse_df_v2, window_len=5)#平滑后的点尺度wse
    # seasonal assessment
    wet_season_dates = [item for item in date_columns if (item.month in wet_months)]
    dry_season_dates = [item for item in date_columns if (item.month not in wet_months)]
    wet_season_wse_df = wse_df_v2[wet_season_dates]
    dry_season_wse_df = wse_df_v2[dry_season_dates]
    if reach_id % 10 == 1:
        critical_fluc = wet_season_wse_df.apply(lambda row: np.nanpercentile(row, 80), axis=1) - dry_season_wse_df.apply(
                            lambda row: np.nanpercentile(row, 20), axis=1)
        critical_median = (wet_season_wse_df.apply(lambda row: np.nanmedian(row), axis=1) + dry_season_wse_df.apply(
                            lambda row: np.nanmedian(row), axis=1))/2 # average of wet and dry season median
        critical_fluc = critical_fluc.median()
        if (pd.isna(critical_fluc)) | (critical_fluc<0) | (critical_fluc>20):
            critical_fluc = 6 # m

        ref_median = critical_median.median()
        if (pd.isna(ref_median)) | (np.abs(ref_median-reach_dem)>15):
            ref_median = initial_median_wse

        critical_median = critical_median.fillna(ref_median)
        critical_median = critical_median.mask(np.abs(critical_median-reach_dem)>15, ref_median)
        
        for date_column in date_columns:
            selected_column = wse_df_v2.loc[:, date_column]
            if date_column.month in wet_months:
                selected_column[selected_column < critical_median - critical_fluc*0.4] = np.nan
            else:
                selected_column[selected_column > critical_median + critical_fluc*0.4] = np.nan
            wse_df_v2.loc[:, date_column] = selected_column
    else:#reservoirs, lakes
        critical_fluc = initial_wse_fluctuation
        if (pd.isna(critical_fluc)) | (critical_fluc<0) | (critical_fluc>50):
            critical_fluc = 25 # m
        
        for date_column in date_columns:
            selected_column = wse_df_v2.loc[:, date_column]
            selected_column[(selected_column > initial_median_wse + critical_fluc) | (selected_column < initial_median_wse - critical_fluc)] = np.nan
            wse_df_v2.loc[:, date_column] = selected_column
    
    wse_df_combined=pd.concat([wse_df[other_columns], wse_df_v2], axis=1)
    #时空水位滤波
    # wse_df_combined = filter_on_reach(wse_df_combined, mode='wse')
    saved_reach_result['points_wse_result'] = wse_df_combined#最终留下的点尺度水位数据
    wse_df_v2 = wse_df_combined[date_columns]#只保留水位数据, columns only contain datetime objects

    median_wses = wse_df_v2.apply(lambda row: np.nanmedian(row) if row.count() >= 5 else np.nan, axis=1)
    saved_reach_result['point_median_wse'] = median_wses.tolist()
    saved_reach_result['reach_median_wse'] = median_wses.median() # a value
    wse_fluctuation = wse_df_v2.apply(lambda row: np.nanmax(row)-np.nanmin(row) if row.count() >= 5 else np.nan, axis=1)
    saved_reach_result['point_median_wse_fluct'] = wse_fluctuation.tolist()
    saved_reach_result['reach_median_wse_fluct'] = wse_fluctuation.median() # a value
    
    #####----------------------------------------------------------- # 计算reach尺度坡度(dire_slope) -----------------------------------------------------------
    reach_slope_df = pd.DataFrame({}, columns=date_columns)
    reach_slope_df.loc[0] = np.nan#记录坡度
    reach_slope_df.loc[1] = np.nan#记录水面线开口
    reach_slope_df.loc[2] = np.nan#记录水位
    #reach_slope_df.loc[2] = np.nan#开口的显著性
    for date_column in date_columns:
        selected_column = wse_df_v2.loc[:, date_column]
        selected_column = selected_column.dropna()
        if selected_column.count() >= 4:
            #保存水位
            reach_slope_df.loc[2, date_column] = selected_column.median()

            d0=pd.Series(selected_column.index, index=selected_column.index)
            X = sm.add_constant(d0)
            #计算水面坡度
            rlm = sm.RLM(selected_column, X, M=sm.robust.norms.HuberT()).fit(maxiter=1000)
            slope = rlm.params.iloc[1]
            reach_slope_df.loc[0, date_column] = slope*1000*100#cm/km
            #求一下水面线开口
            d2 = d0**2
            X2 = pd.concat([d0, d2], axis=1)
            X2 = sm.add_constant(X2)
            rlm2 = sm.RLM(selected_column, X2, M=sm.robust.norms.HuberT()).fit(maxiter=1000)
            a2 = rlm2.params.iloc[2]#x2的系数
            reach_slope_df.loc[1, date_column] = a2

    #将上述结果转化为月尺度水位+坡度
    #包括忽略结冰
    reach_month_wses = []
    reach_month_slopes = []
    reach_month_a2 = []
    reach_month_wses_ignoreice = []
    reach_month_slopes_ignoreice = []
    reach_month_a2_ignoreice = []
    # reach_month_widths_ignoreice = []

    for month in np.arange(1,13):
        month_ok = [date for date in date_columns if date.month==month]
        month_wse = reach_slope_df[month_ok].iloc[2]
        month_slope = reach_slope_df[month_ok].iloc[0]
        month_a2 = reach_slope_df[month_ok].iloc[1]#Series
        mask = ~pd.isna(month_slope)

        month_ok_ignoreice = [date for date in date_columns if (date.month==month) & (reach_iceflag[date.timetuple().tm_yday-1]!=2)]
        month_wse_ignoreice = reach_slope_df[month_ok_ignoreice].iloc[2]
        month_slope_ignoreice = reach_slope_df[month_ok_ignoreice].iloc[0]
        month_a2_ignoreice = reach_slope_df[month_ok_ignoreice].iloc[1]#Series
        mask_ignoreice = ~pd.isna(month_slope_ignoreice)

        # # specifically for widths
        # month_valid_ignoreice = [date for date in width_dynamics.columns if (date.month==month) & (reach_iceflag[date.timetuple().tm_yday-1]!=2)]
        # month_widths_ignoreice = width_dynamics[month_valid_ignoreice].iloc[0]

        # if month_widths_ignoreice.count() >= 2:#加入河宽计算模块
        #     reach_month_widths_ignoreice.append(np.nanmedian(month_widths_ignoreice))
        # else:
        #     reach_month_widths_ignoreice.append(np.nan)

        if mask.sum() >= 2:
            zscore_logic = (abs(stats.zscore(month_slope, nan_policy='omit'))>3) | (abs(stats.zscore(month_wse, nan_policy='omit'))>3)
            month_slope[zscore_logic] = np.nan
            reach_month_slopes.append(month_slope.median())

            month_a2[zscore_logic] = np.nan
            reach_month_a2.append(np.nanmedian(month_a2))

            month_wse[zscore_logic] = np.nan
            reach_month_wses.append(np.nanmedian(month_wse))
        else:
            reach_month_slopes.append(np.nan)
            reach_month_a2.append(np.nan)
            reach_month_wses.append(np.nan)
        
        if mask_ignoreice.sum() >= 2:
            zscore_logic = (abs(stats.zscore(month_slope_ignoreice, nan_policy='omit'))>3) | (abs(stats.zscore(month_wse_ignoreice, nan_policy='omit'))>3)
            month_slope_ignoreice[zscore_logic] = np.nan
            reach_month_slopes_ignoreice.append(month_slope_ignoreice.median())

            month_a2_ignoreice[zscore_logic] = np.nan
            reach_month_a2_ignoreice.append(np.nanmedian(month_a2_ignoreice))

            month_wse_ignoreice[zscore_logic] = np.nan
            reach_month_wses_ignoreice.append(np.nanmedian(month_wse_ignoreice))
        else:
            reach_month_slopes_ignoreice.append(np.nan)
            reach_month_a2_ignoreice.append(np.nan)
            reach_month_wses_ignoreice.append(np.nan)

    saved_reach_result['reach_month_wse_dire'] = reach_month_wses
    saved_reach_result['reach_month_slope_dire'] = reach_month_slopes
    saved_reach_result['reach_month_a2_dire'] = reach_month_a2
    saved_reach_result['reach_month_wse_dire_noice'] = reach_month_wses_ignoreice
    saved_reach_result['reach_month_slope_dire_noice'] = reach_month_slopes_ignoreice
    saved_reach_result['reach_month_a2_dire_noice'] = reach_month_a2_ignoreice
    # saved_reach_result['reach_month_width_dire_noice'] = reach_month_widths_ignoreice
    
    #获取没有ice的dates
    date_columns_ignoreice = [date for date in date_columns if reach_iceflag[date.timetuple().tm_yday-1]!=2]
    # river wse
    wse_df_v2_ignoreice = wse_df_v2[date_columns_ignoreice]#没有ice的水位数据框
    saved_reach_result['points_wse_result_noice'] = wse_df_combined[date_columns_ignoreice] #dataframe
    median_wses = wse_df_v2_ignoreice.apply(lambda row: np.nanmedian(row) if row.count() >= 5 else np.nan, axis=1)
    saved_reach_result['point_median_wse_noice'] = median_wses.tolist()
    saved_reach_result['reach_median_wse_noice'] = median_wses.median()
    wse_fluctuation = wse_df_v2_ignoreice.apply(lambda row: np.nanmax(row)-np.nanmin(row) if row.count() >= 5 else np.nan, axis=1)
    saved_reach_result['point_median_wse_fluct_noice'] = wse_fluctuation.tolist()
    saved_reach_result['reach_median_wse_fluct_noice'] = wse_fluctuation.median()
    # slope result
    saved_reach_result['reach_slope_result'] = reach_slope_df
    saved_reach_result['reach_slope_fluc_dire'] = reach_slope_df.iloc[0].max() - reach_slope_df.iloc[0].min() if reach_slope_df.iloc[0].count()>=10 else np.nan
    saved_reach_result['reach_median_slope_dire'] = reach_slope_df.iloc[0].median() if reach_slope_df.iloc[0].count()>=10 else np.nan
    saved_reach_result['reach_slope_result_noice'] = reach_slope_df[date_columns_ignoreice]
    saved_reach_result['reach_slope_fluc_dire_noice'] = reach_slope_df[date_columns_ignoreice].iloc[0].max() - reach_slope_df[date_columns_ignoreice].iloc[0].min() \
                                                        if reach_slope_df[date_columns_ignoreice].iloc[0].count()>=10 else np.nan
    saved_reach_result['reach_median_slope_dire_noice'] = reach_slope_df[date_columns_ignoreice].iloc[0].median() \
                                                        if reach_slope_df[date_columns_ignoreice].iloc[0].count()>=10 else np.nan
    # # river width
    # saved_reach_result['reach_width_result'] = width_dynamics #dataframe
    
    #求S0（干季坡度~=河床坡度）
    dry_slopes, dry_slopes_ignoreice = [], []
    for date_column in date_columns:
        if date_column.month in extreme_dry_month:
            dry_slopes.append(reach_slope_df.loc[0, date_column])#cm/km
    for date_column in date_columns_ignoreice:
        if date_column.month in extreme_dry_month:
            dry_slopes_ignoreice.append(reach_slope_df.loc[0, date_column])#cm/km
    
    S0 = np.nanmedian(dry_slopes) if (~pd.isna(dry_slopes)).sum() > 3 else np.nan
    S0_ignoreice = np.nanmedian(dry_slopes_ignoreice) if pd.Series(dry_slopes_ignoreice).count() > 3 else np.nan
    saved_reach_result['Slope_0_dire'] = S0
    saved_reach_result['Slope_0_dire_noice'] = S0_ignoreice
    #求相关性
    if pd.Series(np.array(reach_month_wses) - np.array(reach_month_slopes)).count() > 6:
        s1 = pd.Series(reach_month_wses)
        s2 = pd.Series(reach_month_slopes)
        mask = s1.notna() & s2.notna()
        corr, p_value = pearsonr(s1[mask], s2[mask])
        seasonal_slope_fluct = np.nanmax(reach_month_slopes) - np.nanmin(reach_month_slopes)
        seasonal_median_slope = np.nanmedian(reach_month_slopes)
    else:
        corr = np.nan
        p_value = np.nan
        seasonal_slope_fluct = np.nan
        seasonal_median_slope = np.nan
    if pd.Series(np.array(reach_month_wses_ignoreice) - np.array(reach_month_slopes_ignoreice)).count() >= 6:
        s1 = pd.Series(reach_month_wses_ignoreice)
        s2 = pd.Series(reach_month_slopes_ignoreice)
        mask = s1.notna() & s2.notna()
        corr_ignoreice, p_value_ignoreice = pearsonr(s1[mask], s2[mask])
        seasonal_slope_fluct_ignoreice = np.nanmax(reach_month_slopes_ignoreice) - np.nanmin(reach_month_slopes_ignoreice)
        seasonal_median_slope_ignoreice = np.nanmedian(reach_month_slopes_ignoreice)
    else:
        corr_ignoreice = np.nan
        p_value_ignoreice = np.nan
        seasonal_slope_fluct_ignoreice = np.nan
        seasonal_median_slope_ignoreice = np.nan

    saved_reach_result['wse-slope-corr_dire'] = corr#seasonal
    saved_reach_result['wse-slope-p_dire'] = p_value
    saved_reach_result['wse-slope-corr_dire_noice'] = corr_ignoreice
    saved_reach_result['wse-slope-p_dire_noice'] = p_value_ignoreice
    saved_reach_result['reach_seasonal_slope_fluct_dire'] = seasonal_slope_fluct
    saved_reach_result['reach_seasonal_median_slope_dire'] = seasonal_median_slope
    saved_reach_result['reach_seasonal_slope_fluct_dire_noice'] = seasonal_slope_fluct_ignoreice
    saved_reach_result['reach_seasonal_median_slope_dire_noice'] = seasonal_median_slope_ignoreice
    #求湿季坡度（不包括结冰期）
    wet_season_columns = [item for item in date_columns_ignoreice if (item.month in wet_months)]#全球需要调整
    reach_slope_df_wet = reach_slope_df[wet_season_columns]
    wet_slope = reach_slope_df_wet.iloc[0].median() if reach_slope_df_wet.iloc[0].count() >= 5 else np.nan
    wet_dry_diff = wet_slope - S0_ignoreice
    wet_dry_diff_intensity = wet_dry_diff/abs(S0_ignoreice)*100
    saved_reach_result['reach_wet_slope_dire_noice'] = wet_slope
    saved_reach_result['reach_w-d_diff_percentage_dire_noice'] = wet_dry_diff_intensity

    # 计算湿季相关性
    temp_month_wses = [item for idx, item in enumerate(reach_month_wses_ignoreice) if (idx+1) not in extreme_dry_month]
    temp_month_slopes = [item for idx, item in enumerate(reach_month_slopes_ignoreice) if (idx+1) not in extreme_dry_month]#7*1
    if pd.Series(np.array(temp_month_wses) - np.array(temp_month_slopes)).count() >= 5:
        s1 = pd.Series(temp_month_wses)
        s2 = pd.Series(temp_month_slopes)
        mask = s1.notna() & s2.notna()
        corr_ignoreice, p_value_ignoreice = pearsonr(s1[mask], s2[mask])
    else:
        corr_ignoreice = np.nan
        p_value_ignoreice = np.nan
    saved_reach_result['wet_corr_dire_noice'] = corr_ignoreice
    saved_reach_result['wet_p_dire_noice'] = p_value_ignoreice
    # # 计算宽度和水位相关性
    # corr, p_value = cal_corr_and_p(reach_month_wses_ignoreice, reach_month_widths_ignoreice, 5)
    # saved_reach_result['width-wse-corr_dire_noice'] = corr
    # saved_reach_result['width-wse-p_dire_noice'] = p_value
    # # estimate the river depth (elevation)
    # bathymetry_result = estimate_bathymetry(reach_month_widths_ignoreice, reach_month_wses_ignoreice, 5, id_row, reach_id, reach_width)
    # saved_reach_result['bathymetry_info_dire_noice_bymonth'] = bathymetry_result

    #####----------------------------------------------------------- # 计算点尺度坡度(point_slope_df) -----------------------------------------------------------
    point_slope_df = wse_df.copy()
    point_slope_df.loc[:, date_columns] = np.nan
    hw = 2
    reference_number = 3
    for date_column in date_columns:
        selected_column = wse_df_v2.loc[distance_index, date_column]
        for j in range(len(distance_index)):
            idx_lo = max(0, j-hw)
            idx_hi = min(len(distance_index), j+hw+1)
            d_neigh = distance_index[idx_lo: idx_hi]#m
            wse_neigh = selected_column[distance_index[idx_lo: idx_hi]]

            ok =  ~pd.isna(wse_neigh)
            if ok.sum()>=reference_number:#4->3
                d_ok = np.array(d_neigh)[ok.values]#array
                wse_ok = wse_neigh[ok]#series
                d0 = pd.Series(d_ok-d_ok.mean(), index=wse_ok.index)
                X = sm.add_constant(d0)
                rlm = sm.RLM(wse_ok, X, M=sm.robust.norms.HuberT()).fit(maxiter=1000)
                slope = rlm.params.iloc[1]
                point_slope_df.at[distance_index[j], date_column] = slope*1000*100 #m/m->cm/km
    
    # filter slope anomalies    
    for dis in distance_index:
        dis_values = point_slope_df.loc[dis, date_columns]
        dis_values_median = dis_values.abs().median()
        if pd.isna(dis_values_median):
            continue

        temp_fluc = np.nanpercentile(dis_values.abs(), 85)-np.nanpercentile(dis_values.abs(), 15)
        if reach_slope != 0:
            anomaly_mask = (dis_values.abs() > dis_values_median*10) | (dis_values.abs() > abs(reach_slope)*2) | \
                            (dis_values.abs() > dis_values_median+temp_fluc*1.5)
        else:
            anomaly_mask = (dis_values.abs() > dis_values_median*10) | \
                            (dis_values.abs() > dis_values_median+temp_fluc*1.5)
            
        dis_values[anomaly_mask] = np.nan
        point_slope_df.loc[dis, date_columns] = dis_values

    # #坡度时空滤波
    # point_slope_df = filter_on_reach(point_slope_df, mode='slope')
    # #print(f'Slope count: {item['point_slope_result'][date_columns].count().sum()} -> {point_slope_df[date_columns].count().sum()}')

    saved_reach_result['point_slope_result'] = point_slope_df
    saved_reach_result['point_slope_result_noice'] = point_slope_df[date_columns_ignoreice] #dataframe
    #calculate slope fluctuation
    point_slope_df_v2 = point_slope_df[date_columns]
    median_slopes = point_slope_df_v2.apply(lambda row: np.nanmedian(row) if row.count() >= 5 else np.nan, axis=1)
    slope_fluc = point_slope_df_v2.apply(lambda row: np.nanmax(row)-np.nanmin(row) if row.count() >= 5 else np.nan, axis=1)
    saved_reach_result['point_median_slope'] = median_slopes.tolist()
    saved_reach_result['point_slope_fluc'] = slope_fluc.tolist()

    temp_date_slopes = point_slope_df_v2.apply(lambda col: col.median() if col.count()>=3 else np.nan, axis=0)
    saved_reach_result['reach_slope_fluc_point'] = temp_date_slopes.max() - temp_date_slopes.min() if temp_date_slopes.count()>=10 else np.nan
    saved_reach_result['reach_median_slope_point'] = temp_date_slopes.median() if temp_date_slopes.count()>=10 else np.nan
    temp_date_slopes_ignoreice = point_slope_df_v2[date_columns_ignoreice].apply(lambda col: col.median() if col.count()>=3 else np.nan, axis=0)
    saved_reach_result['reach_slope_fluc_point_noice'] = temp_date_slopes_ignoreice.max() - temp_date_slopes_ignoreice.min() \
                                                        if temp_date_slopes_ignoreice.count()>=10 else np.nan
    saved_reach_result['reach_median_slope_point_noice'] = temp_date_slopes_ignoreice.median() \
                                                        if temp_date_slopes_ignoreice.count()>=10 else np.nan

    #计算point版本的月水位和坡度
    months_slopes, months_wses = [], []
    months_slopes_ignoreice, months_wses_ignoreice = [], []
    for month in np.arange(1,13):
        selected_date = [item for item in date_columns if item.month == month]
        selected_df = point_slope_df_v2.loc[:, selected_date]
        non_nan_count = selected_df.count().sum()
        if non_nan_count>=10:
            month_median_value = selected_df.median(axis=None)
        else:
            month_median_value = np.nan
        months_slopes.append(month_median_value)
        selected_df = wse_df_v2.loc[:, selected_date]
        non_nan_count = selected_df.count().sum()
        if non_nan_count>=10:
            month_median_value = selected_df.median(axis=None)
        else:
            month_median_value = np.nan
        months_wses.append(month_median_value)
        # ignore ice
        selected_date = [date for date in date_columns if (date.month==month) & (reach_iceflag[date.timetuple().tm_yday-1]!=2)]
        selected_df = point_slope_df_v2.loc[:, selected_date]
        non_nan_count = selected_df.count().sum()
        if non_nan_count>=10:
            month_median_value = selected_df.median(axis=None)
        else:
            month_median_value = np.nan
        months_slopes_ignoreice.append(month_median_value)
        selected_df = wse_df_v2.loc[:, selected_date]
        non_nan_count = selected_df.count().sum()
        if non_nan_count>=10:
            month_median_value = selected_df.median(axis=None)
        else:
            month_median_value = np.nan
        months_wses_ignoreice.append(month_median_value)
    saved_reach_result['reach_month_wse_point'] = months_wses
    saved_reach_result['reach_month_slope_point'] = months_slopes
    saved_reach_result['reach_month_wse_point_noice'] = months_wses_ignoreice
    saved_reach_result['reach_month_slope_point_noice'] = months_slopes_ignoreice

    #求S0_point（干季坡度~=河床坡度）
    dry_slopes, dry_slopes_ignoreice = [], []
    for date_column in date_columns:
        if date_column.month in extreme_dry_month:
            selected_column = point_slope_df_v2.loc[:, date_column]
            if selected_column.count() >= 3:
                dry_slopes.append(selected_column.median())#cm/km
    for date_column in date_columns_ignoreice:
        if date_column.month in extreme_dry_month:
            selected_column = point_slope_df_v2.loc[:, date_column]
            if selected_column.count() >= 3:
                dry_slopes_ignoreice.append(selected_column.median())#cm/km

    S0 = np.nanmedian(dry_slopes) if (~pd.isna(dry_slopes)).sum() > 3 else np.nan
    S0_ignoreice = np.nanmedian(dry_slopes_ignoreice) if pd.Series(dry_slopes_ignoreice).count() > 3 else np.nan
    saved_reach_result['Slope_0_point'] = S0
    saved_reach_result['Slope_0_point_noice'] = S0_ignoreice

    #求相关性
    if pd.Series(np.array(months_wses) - np.array(months_slopes)).count() > 6:
        s1 = pd.Series(months_wses)
        s2 = pd.Series(months_slopes)
        mask = s1.notna() & s2.notna()
        corr, p_value = pearsonr(s1[mask], s2[mask])
        seasonal_slope_fluct = np.nanmax(months_slopes) - np.nanmin(months_slopes)
        seasonal_median_slope = np.nanmedian(months_slopes)
    else:
        corr = np.nan
        p_value = np.nan
        seasonal_slope_fluct = np.nan
        seasonal_median_slope = np.nan
    if pd.Series(np.array(months_wses_ignoreice) - np.array(months_slopes_ignoreice)).count() >= 6:
        s1 = pd.Series(months_wses_ignoreice)
        s2 = pd.Series(months_slopes_ignoreice)
        mask = s1.notna() & s2.notna()
        corr_ignoreice, p_value_ignoreice = pearsonr(s1[mask], s2[mask])
        seasonal_slope_fluct_ignoreice = np.nanmax(months_slopes_ignoreice) - np.nanmin(months_slopes_ignoreice)
        seasonal_median_slope_ignoreice = np.nanmedian(months_slopes_ignoreice)
    else:
        corr_ignoreice = np.nan
        p_value_ignoreice = np.nan
        seasonal_slope_fluct_ignoreice = np.nan
        seasonal_median_slope_ignoreice = np.nan

    saved_reach_result['wse-slope-corr_point'] = corr
    saved_reach_result['wse-slope-p_point'] = p_value
    saved_reach_result['wse-slope-corr_point_noice'] = corr_ignoreice
    saved_reach_result['wse-slope-p_point_noice'] = p_value_ignoreice
    saved_reach_result['reach_seasonal_slope_fluct_point'] = seasonal_slope_fluct
    saved_reach_result['reach_seasonal_median_slope_point'] = seasonal_median_slope
    saved_reach_result['reach_seasonal_slope_fluct_point_noice'] = seasonal_slope_fluct_ignoreice
    saved_reach_result['reach_seasonal_median_slope_point_noice'] = seasonal_median_slope_ignoreice
    #求湿季坡度（不包括结冰期）
    point_slope_df_wet = point_slope_df_v2[wet_season_columns]
    wet_slope = point_slope_df_wet.median(axis=None) if point_slope_df_wet.count().sum() >= 15 else np.nan
    wet_dry_diff = wet_slope - S0_ignoreice
    wet_dry_diff_intensity = wet_dry_diff/abs(S0_ignoreice)*100
    saved_reach_result['reach_wet_slope_point_noice'] = wet_slope
    saved_reach_result['reach_w-d_diff_percentage_point_noice'] = wet_dry_diff_intensity
    # 保存干湿季坡度 dataframe
    dry_season_columns = [item for item in date_columns if item not in wet_season_columns]
    point_slope_df_dry = point_slope_df_v2[dry_season_columns]
    saved_reach_result['point_slope_result_wet'] = point_slope_df_wet
    saved_reach_result['point_slope_result_dry'] = point_slope_df_dry

    #只计算非干季的相关系数
    temp_month_wses = [item for idx, item in enumerate(months_wses_ignoreice) if (idx+1) not in extreme_dry_month]
    temp_month_slopes = [item for idx, item in enumerate(months_slopes_ignoreice) if (idx+1) not in extreme_dry_month]#7*1
    if pd.Series(np.array(temp_month_wses) - np.array(temp_month_slopes)).count() >= 5:
        s1 = pd.Series(temp_month_wses)
        s2 = pd.Series(temp_month_slopes)
        mask = s1.notna() & s2.notna()
        corr_ignoreice, p_value_ignoreice = pearsonr(s1[mask], s2[mask])
    else:
        corr_ignoreice = np.nan
        p_value_ignoreice = np.nan
    saved_reach_result['wet_corr_point_noice'] = corr_ignoreice
    saved_reach_result['wet_p_point_noice'] = p_value_ignoreice
    # # 计算宽度和水位相关性
    # corr, p_value = cal_corr_and_p(months_wses_ignoreice, reach_month_widths_ignoreice, 5)
    # saved_reach_result['width-wse-corr_point_noice'] = corr
    # saved_reach_result['width-wse-p_point_noice'] = p_value
    # # estimate the river depth (elevation)
    # bathymetry_result = estimate_bathymetry(reach_month_widths_ignoreice, months_wses_ignoreice, 5, id_row, reach_id, reach_width)
    # saved_reach_result['bathymetry_info_point_noice_bymonth'] = bathymetry_result

    # # merge width and wse results, 合并水位和河宽dataframe
    # width_wse_result = pd.concat([wse_df_v2_ignoreice, width_dynamics], axis=0) # only including datetime objs
    # saved_reach_result['width-wse-result'] = width_wse_result

    # widths_series = np.array(width_wse_result.loc['width'].values)
    # wse_rows = width_wse_result.loc[wse_df_v2_ignoreice.index] # df
    # wse_series = np.array(wse_rows.apply(lambda column: np.nanmedian(column) if column.count() >= 3 else np.nan, axis=0).values)
    # # using all point
    # bathymetry_result = estimate_bathymetry(widths_series, wse_series, 10, id_row, reach_id, reach_width)
    # saved_reach_result['bathymetry_info_noice_bypoint'] = bathymetry_result

    # 写入日志
    log_text = (f'【{id_row}-{reach_id}】\n'
           f'Monthly wses dire (no ice): {reach_month_wses_ignoreice}\n'
           f'Monthly slope dire (no ice): {reach_month_slopes_ignoreice}\n'
        #    f'Monthly widths dire (no ice): {reach_month_widths_ignoreice}\n'
           f'WSE-Slope Corr dire (no ice): {saved_reach_result['wse-slope-corr_dire_noice']:.2f}\n'
        #    f'WSE-Width Corr dire (no ice): {saved_reach_result['width-wse-corr_dire_noice']:.2f}\n'
           f'Monthly wses point (no ice): {months_wses_ignoreice}\n'
           f'Monthly slope point (no ice): {months_slopes_ignoreice}\n'
           f'WSE-Slope Corr point (no ice): {saved_reach_result['wse-slope-corr_point_noice']:.2f}\n'
        #    f'WSE-Width Corr point (no ice): {saved_reach_result['width-wse-corr_point_noice']:.2f}'
           )
    logging.info(log_text)
    logging.info(f'【{id_row}-{reach_id}】 processed completed!')

    return saved_reach_result

def cal_corr_and_p(x1: np.array, x2: np.array, least_num: int):
    if pd.Series(np.array(x1) - np.array(x2)).count() >= least_num:
        s1 = pd.Series(x1)
        s2 = pd.Series(x2)
        mask = s1.notna() & s2.notna()
        corr, p_value = pearsonr(s1[mask], s2[mask])
    else:
        corr = np.nan
        p_value = np.nan
    return corr, p_value

def estimate_bathymetry(widths: np.array, wses: np.array, least_num: int, idx, reachid, prior_width):
    # use the width-wse relationship to estimate the elevation of river bed
    width_series = pd.Series(widths)
    wse_series = pd.Series(wses)

    mask = width_series.notna() & wse_series.notna()
    width_series = width_series[mask]
    wse_series = wse_series[mask] #valid

    if prior_width > 1000:
        initial_depth = 20
    elif prior_width > 500:
        initial_depth = 13
    elif prior_width > 100:
        initial_depth = 7.5
    else:
        initial_depth = 5

    if len(width_series) < least_num:
        logging.error(f'【{idx}-{reachid}】Not enough data to estimate bathymetry: {len(width_series)} < {least_num}')
        return {'h0_final': np.nan, 'R2': np.nan, 'r': np.nan, 
                'a': np.nan, 'b': np.nan, 'reasonable': False, 'h0_inital': np.nan}
    
    normal_wse_fluct = np.percentile(wse_series, 90) - np.percentile(wse_series, 10)
    low_wse = np.percentile(wse_series, 10)

    try:
        def power_function(width, a, b, h0):
            return a * np.power(width, b) + h0

        initial_guess = [1.0, 1.5, np.min(wse_series)] #a, b, h0
        bounds = ([0.0001, 0.001, -np.inf], [20, 3.5, np.min(wse_series)])

        popt, pcov = curve_fit(power_function, width_series.values, wse_series.values, 
                                p0=initial_guess, bounds=bounds, maxfev=5000)
        a_fitted, b_fitted, h0_fitted = popt

        wse_fitted = power_function(wse_series.values, *popt)
        r2 = calc_nse(wse_series.values, wse_fitted)
        corr, _ = cal_corr_and_p(wse_series.values, wse_fitted, least_num)

        if h0_fitted < low_wse-max(normal_wse_fluct*1.5, initial_depth):
            logging.error(f'【{idx}-{reachid}】Unreasonable bathymetry estimated: {h0_fitted} using power fitting, r2: {r2}')
            return {'h0_final': low_wse-max(normal_wse_fluct*1.5, initial_depth), 'R2': r2, 'r': corr, 
                        'a': a_fitted, 'b': b_fitted, 'reasonable': False, 'h0_inital': h0_fitted}
        else:
            logging.info(f'【{idx}-{reachid}】Reasonable bathymetry estimated: {h0_fitted} using power fitting, r2: {r2}')
            return {'h0_final': h0_fitted, 'R2': r2, 'r': corr, 
                        'a': a_fitted, 'b': b_fitted, 'reasonable': True, 'h0_inital': h0_fitted}

    except Exception as e:
        logging.error(f'【{idx}-{reachid}】Error in estimating bathymetry: {e}')
        return {'h0_final': np.nan, 'R2': np.nan, 'r': np.nan, 
                'a': np.nan, 'b': np.nan, 'reasonable': False, 'h0_inital': np.nan}

def find_upstreams_all(cur_reachid, reach_gdf, collected_reachids, endreachid=None, max_serch=10, confluence_exit=True):
    # exit automatically when encounting confluence or reaching the max search
    # 包含汇流口上游一个reach & dam reach
    if endreachid is None:
        pass
    else:
        if cur_reachid == endreachid:
            return collected_reachids
    if (max_serch <= 0) | (cur_reachid % 10 == 4):
        return collected_reachids
        
    cur_reach = reach_gdf[reach_gdf['reach_id']==cur_reachid]
    if len(cur_reach) == 0:
        return collected_reachids

    up_reachid = cur_reach['rch_id_up'].iloc[0]
    if pd.isna(up_reachid) or up_reachid == '' or up_reachid is None:
        return collected_reachids
    
    up_reachid = [int(item) for item in up_reachid.split(' ') if item]

    if len(up_reachid) == 0:
        return collected_reachids
    if len(up_reachid) > 1:
        up_width = [reach_gdf[reach_gdf['reach_id']==item]['width'].values[0] if item in reach_gdf['reach_id'].tolist() else 0 for item in up_reachid]
        up_width = np.array(up_width)
        try:
            up_up_reachid = [reach_gdf[reach_gdf['reach_id']==item]['rch_id_up'].iloc[0] for item in up_reachid] # ['', '']
            up_up_width = []
            for reach_id_list in up_up_reachid:
                reach_id_int = [int(item) for item in reach_id_list.split(' ') if item]
                reach_id_int = reach_id_int[0]
                up_up_width.append(reach_gdf[reach_gdf['reach_id']==reach_id_int]['width'].values[0])
            up_up_width = np.array(up_up_width)
            up_width = up_width + up_up_width * 1.5
        except:
            pass
        max_width_index = np.argmax(up_width)
        collected_reachids.append(up_reachid[max_width_index])
        if confluence_exit:
            return collected_reachids
        else:
            return find_upstreams_all(up_reachid[max_width_index], reach_gdf, collected_reachids, endreachid, max_serch-1, confluence_exit)
    # single upstream reach
    if up_reachid[0] % 10 == 4:
        collected_reachids.append(up_reachid[0])
        return collected_reachids
    if up_reachid[0] not in reach_gdf['reach_id'].tolist():
        return collected_reachids

    collected_reachids.append(up_reachid[0])
    return find_upstreams_all(up_reachid[0], reach_gdf, collected_reachids, endreachid, max_serch-1, confluence_exit)

def find_dnstreams(cur_reachid, reach_gdf, collected_reachids, max_serch=10, confluence_exit=True):
    '''
    cur_reachid : current reach id
    reach_gdf : reach dataframe
    collected_reachids : []
    max_serch : maximum search depth
    confluence_exit: is go ahead when meet the confluence
    遇到大坝(reachid ends with 4)则停止搜索，遇到湖泊或者水库不停止，遇到分叉则停止
    include the dam reach or the reach, which is downstream reach of confluence
    '''
    if (max_serch <= 0) | (cur_reachid % 10 == 4):
        return collected_reachids

    cur_reach = reach_gdf[reach_gdf['reach_id']==cur_reachid]
    
    if len(cur_reach) == 0:
        return collected_reachids

    dn_reachid = cur_reach['rch_id_dn'].iloc[0]
    if pd.isna(dn_reachid) or dn_reachid == '' or dn_reachid is None:
        return collected_reachids
    
    dn_reachid = [int(item) for item in dn_reachid.split(' ') if item]

    if len(dn_reachid) == 0:
        return collected_reachids
    if len(dn_reachid) > 1:
        # select the downstream reach with larger width to go ahead
        dn_width = [reach_gdf[reach_gdf['reach_id']==item]['width'].values[0] if item in reach_gdf['reach_id'].tolist() else 0 for item in dn_reachid]
        dn_width = np.array(dn_width)
        max_width_index = np.argmax(dn_width)
        collected_reachids.append(dn_reachid[max_width_index])
        if confluence_exit:
            return collected_reachids
        else:
            return find_dnstreams(dn_reachid[max_width_index], reach_gdf, collected_reachids, max_serch-1, confluence_exit)

    # only one downstream reach
    if dn_reachid[0] % 10 == 4:
        collected_reachids.append(dn_reachid[0])
        return collected_reachids
    if dn_reachid[0] not in reach_gdf['reach_id'].tolist():
        return collected_reachids
    
    dn_reach = reach_gdf[reach_gdf['reach_id']==dn_reachid[0]]
    if len(dn_reach) == 0:
        return collected_reachids
    else:
        if confluence_exit:
            up_ids = dn_reach['rch_id_up'].iloc[0]
            up_reachids = [int(item) for item in up_ids.split(' ') if item]
            if len(up_reachids) > 1:
                collected_reachids.append(dn_reachid[0])
                return collected_reachids
            else:
                collected_reachids.append(dn_reachid[0])
        else:
            collected_reachids.append(dn_reachid[0])
    
    return find_dnstreams(dn_reachid[0], reach_gdf, collected_reachids, max_serch-1, confluence_exit)

def Poly2Fit(x, y):
    """
    尝试二次鲁棒最小二乘拟合，如果不满足条件则降级为一次拟合
    
    参数:
        x: 自变量，可以是 list, ndarray 或 Series
        y: 因变量，可以是 list, ndarray 或 Series
    
    返回:
        a0, a1, a2: 拟合系数
            二次拟合: y = a0 + a1*x + a2*x^2
            一次拟合: y = a0 + a1*x, a2=0
    """
    # 转换为 ndarray
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    
    # 过滤 NaN 值
    valid_mask = np.isfinite(x) & np.isfinite(y)
    x = x[valid_mask]
    y = y[valid_mask]
    
    if len(x) < 3:
        raise ValueError("至少需要 3 个有效数据点进行拟合")
    
    # 尝试二次拟合
    try:
        poly = PolynomialFeatures(degree=2, include_bias=False)
        x_poly = poly.fit_transform(x.reshape(-1, 1)) # [x, x*2], num_sample * num_feature
        X = sm.add_constant(x_poly)
        rlm = sm.RLM(y, X, M=sm.robust.norms.TukeyBiweight()).fit(maxiter=1000)
        a0, a1, a2 = float(rlm.params[0]), float(rlm.params[1]), float(rlm.params[2])
        
        # # 检查条件 1: a2 <= 0
        # if a2 <= 0:
        #     # print(f"二次项系数 a2={a2:.6f} <= 0，降级为一次拟合")
        #     return _linear_fit(x, y)
        
        # # 检查条件 2: 最小值位置是否在 [x_min+10, x_max-10] 范围内
        # x_min, x_max = x.min(), x.max()
        # x0 = -a1 / (2 * a2)  # 二次函数的最小值位置
        
        # if x_min + 10 <= x0 <= x_max - 10:
        #     # print(f"最小值位置 x0={x0:.2f} 在 [{x_min+10:.2f}, {x_max-10:.2f}] 内，降级为一次拟合")
        #     return _linear_fit(x, y)
        
        # # 满足所有条件，返回二次拟合结果
        return a0, a1, a2
        
    except Exception as e:
        print(f"二次拟合失败: {e}，降级为一次拟合")
        return _linear_fit(x, y)


def _linear_fit(x, y):
    """一次鲁棒最小二乘拟合的辅助函数"""
    X = sm.add_constant(x)
    rlm = sm.RLM(y, X, M=sm.robust.norms.TukeyBiweight()).fit(maxiter=1000)
    a0, a1 = float(rlm.params[0]), float(rlm.params[1])
    a2 = 0.0
    return a0, a1, a2

def hampel_filter(values, window_size=5, n_sigmas=3):
    """简单的 Hample 滤波，循环方式实现。"""
    vals = values.copy()
    n = len(vals)
    for i in range(n):
        start = max(0, i - window_size)
        end = min(n, i + window_size + 1)
        window = vals[start:end]
        median = np.nanmedian(window)
        mad = np.nanmedian(np.abs(window - median))
        if mad == 0:
            continue
        thresh = n_sigmas * 1.4826 * mad
        if np.abs(vals[i] - median) > thresh:
            vals[i] = median
    return vals

# def add_simulated_error(wse_df_combined, error_mean, error_std):
#     date_columns = [c for c in wse_df_combined.columns if isinstance(c, datetime.datetime)]
#     for date_column in date_columns:
#         error_array = np.random.normal(loc=error_mean, scale=error_std, size=len(wse_df_combined))
#         error_series = pd.Series(error_array, index=wse_df_combined.index)

#         wse_df_combined.loc[:, date_column] = wse_df_combined.loc[:, date_column] + error_series

#     return wse_df_combined
def add_simulated_error(wse_df_raw, error_mean, total_error_std, reach_random_std, use_sys_error=False):
    """
    自适应误差分解的蒙特卡洛加噪函数
    - total_error_std: 总观测误差 (例如之前设定的 0.39m)
    - reach_random_std: 从残差中计算出的该河段实际独立随机误差
    """
    wse_df = wse_df_raw.copy()
    date_columns = [c for c in wse_df.columns if isinstance(c, datetime.datetime)]
    
    if pd.isna(reach_random_std) or reach_random_std > total_error_std:
        valid_random_std = total_error_std
        sys_std = 0.0
    else:
        valid_random_std = reach_random_std
        sys_std = np.sqrt(total_error_std**2 - valid_random_std**2)
    
    if not use_sys_error:
        sys_std = 0.0
    
    # size: (1, 观测天数)
    sys_shift = np.random.normal(loc=error_mean, scale=sys_std, size=(1, len(date_columns)))
    
    # size: (节点数量, 观测天数)
    random_noise = np.random.normal(loc=0, scale=valid_random_std, size=(len(wse_df), len(date_columns)))
    
    # Numpy 的广播机制会自动把 1行的 sys_shift 叠加到 DataFrame 的每一行上
    wse_df[date_columns] = wse_df[date_columns] + sys_shift + random_noise

    return wse_df

def update_reach_result(args):
    # update WSS result based on refined point_wse_df
    id_row, raw_reach_result, constant_params, wet_season_ds = args # normally, error_mean and error_std = 0

    nc_iceflags = constant_params['nc_iceflags']
    nc_reachids = constant_params['nc_reachids']
    log_saved_path = constant_params['log_saved_path']

    reach_id = raw_reach_result['reach_id']
    reach_lon = raw_reach_result['reach_lon']
    reach_lat = raw_reach_result['reach_lat']
    reach_width = raw_reach_result['reach_width']
    reach_slope = raw_reach_result['reach_slope']# cm/km
    # reach_month_widths_ignoreice = raw_reach_result['reach_month_width_dire_noice']

    setup_worker_logging(log_saved_path)
    months = np.arange(1,13)

    logging.info(f"【{id_row}-{reach_id}】Starting processing reach (second calculation)")

    #计算干湿季
    lon_idx = np.argmin(np.abs(wet_season_ds['lon'].values - reach_lon))
    lat_idx = np.argmin(np.abs(wet_season_ds['lat'].values - reach_lat))
    start_wet_month = wet_season_ds['start_month'].values[lat_idx, lon_idx]
    end_wet_month = wet_season_ds['end_month'].values[lat_idx, lon_idx]

    if start_wet_month == 1:
        extreme_dry_month = [7, 8, 9, 10, 11]
    elif start_wet_month <= 6:
        extreme_dry_month = months[:start_wet_month-2].tolist() + months[end_wet_month+1:].tolist()
    else:
        extreme_dry_month = months[start_wet_month-7:start_wet_month-2].tolist()

    if start_wet_month <= 8:
        wet_months = np.arange(start_wet_month, end_wet_month+1).tolist()
    else:
        wet_months = months[start_wet_month-1:].tolist() + months[:end_wet_month].tolist()
    
    #获取结冰信息
    reach_iceflag = update_iceflag_main(nc_iceflags, reach_id, nc_reachids, reach_lat)#[366]
    
    # update wse result
    wse_df_combined = raw_reach_result['points_wse_result'] #include non-date columns
    # add simulated error for wse_df_combined, sensitivity test
    # wse_df_combined = add_simulated_error(wse_df_combined, error_mean, error_std)

    date_columns = [c for c in wse_df_combined.columns if isinstance(c, datetime.datetime)]
    wse_df_v2 = wse_df_combined[date_columns]#只保留水位数据, columns only contain datetime objects
    distance_index = wse_df_combined.index

    median_wses = wse_df_v2.apply(lambda row: np.nanmedian(row) if row.count() >= 5 else np.nan, axis=1)
    raw_reach_result['point_median_wse'] = median_wses.tolist()
    raw_reach_result['reach_median_wse'] = median_wses.median() # a value
    wse_fluctuation = wse_df_v2.apply(lambda row: np.nanmax(row)-np.nanmin(row) if row.count() >= 5 else np.nan, axis=1)
    raw_reach_result['point_median_wse_fluct'] = wse_fluctuation.tolist()
    raw_reach_result['reach_median_wse_fluct'] = wse_fluctuation.median() # a value
    
    #####----------------------------------------------------------- # 计算reach尺度坡度(dire_slope) -----------------------------------------------------------
    reach_slope_df = pd.DataFrame({}, columns=date_columns)
    reach_slope_df.loc[0] = np.nan#记录坡度
    reach_slope_df.loc[1] = np.nan#记录水面线开口
    reach_slope_df.loc[2] = np.nan#记录水位
    #reach_slope_df.loc[2] = np.nan#开口的显著性

    residual_df = pd.DataFrame(np.nan, columns=date_columns, index=wse_df_v2.index, dtype=float)
    
    for date_column in date_columns:
        selected_column = wse_df_v2.loc[:, date_column]
        selected_column = selected_column.dropna()
        if selected_column.count() >= 4:
            #保存水位
            reach_slope_df.loc[2, date_column] = selected_column.median()

            d0=pd.Series(selected_column.index, index=selected_column.index)
            X = sm.add_constant(d0)
            #计算水面坡度
            rlm = sm.RLM(selected_column, X, M=sm.robust.norms.HuberT()).fit(maxiter=1000)
            slope = rlm.params.iloc[1]
            reach_slope_df.loc[0, date_column] = slope*1000*100#cm/km
            #求一下水面线开口
            d2 = d0**2
            X2 = pd.concat([d0, d2], axis=1)
            X2 = sm.add_constant(X2)
            rlm2 = sm.RLM(selected_column, X2, M=sm.robust.norms.HuberT()).fit(maxiter=1000)
            a2 = rlm2.params.iloc[2]#x2的系数
            reach_slope_df.loc[1, date_column] = a2

            # record the residual (random errors in obs), linear fit
            residual_df.loc[selected_column.index, date_column] = rlm.resid

    #将上述结果转化为月尺度水位+坡度
    #包括忽略结冰
    reach_month_wses = []
    reach_month_slopes = []
    reach_month_a2 = []
    reach_month_wses_ignoreice = []
    reach_month_slopes_ignoreice = []
    reach_month_a2_ignoreice = []

    for month in np.arange(1,13):
        month_ok = [date for date in date_columns if date.month==month]
        month_wse = reach_slope_df[month_ok].iloc[2]
        month_slope = reach_slope_df[month_ok].iloc[0]
        month_a2 = reach_slope_df[month_ok].iloc[1]#Series
        mask = ~pd.isna(month_slope)

        month_ok_ignoreice = [date for date in date_columns if (date.month==month) & (reach_iceflag[date.timetuple().tm_yday-1]!=2)]
        month_wse_ignoreice = reach_slope_df[month_ok_ignoreice].iloc[2]
        month_slope_ignoreice = reach_slope_df[month_ok_ignoreice].iloc[0]
        month_a2_ignoreice = reach_slope_df[month_ok_ignoreice].iloc[1]#Series
        mask_ignoreice = ~pd.isna(month_slope_ignoreice)

        if mask.sum() >= 2:
            zscore_logic = (abs(stats.zscore(month_slope, nan_policy='omit'))>3) | (abs(stats.zscore(month_wse, nan_policy='omit'))>3)
            month_slope[zscore_logic] = np.nan
            reach_month_slopes.append(month_slope.median())

            month_a2[zscore_logic] = np.nan
            reach_month_a2.append(np.nanmedian(month_a2))

            month_wse[zscore_logic] = np.nan
            reach_month_wses.append(np.nanmedian(month_wse))
        else:
            reach_month_slopes.append(np.nan)
            reach_month_a2.append(np.nan)
            reach_month_wses.append(np.nan)
        
        if mask_ignoreice.sum() >= 2:
            zscore_logic = (abs(stats.zscore(month_slope_ignoreice, nan_policy='omit'))>3) | (abs(stats.zscore(month_wse_ignoreice, nan_policy='omit'))>3)
            month_slope_ignoreice[zscore_logic] = np.nan
            reach_month_slopes_ignoreice.append(month_slope_ignoreice.median())

            month_a2_ignoreice[zscore_logic] = np.nan
            reach_month_a2_ignoreice.append(np.nanmedian(month_a2_ignoreice))

            month_wse_ignoreice[zscore_logic] = np.nan
            reach_month_wses_ignoreice.append(np.nanmedian(month_wse_ignoreice))
        else:
            reach_month_slopes_ignoreice.append(np.nan)
            reach_month_a2_ignoreice.append(np.nan)
            reach_month_wses_ignoreice.append(np.nan)

    raw_reach_result['reach_month_wse_dire'] = reach_month_wses
    raw_reach_result['reach_month_slope_dire'] = reach_month_slopes
    raw_reach_result['reach_month_a2_dire'] = reach_month_a2
    raw_reach_result['reach_month_wse_dire_noice'] = reach_month_wses_ignoreice
    raw_reach_result['reach_month_slope_dire_noice'] = reach_month_slopes_ignoreice
    raw_reach_result['reach_month_a2_dire_noice'] = reach_month_a2_ignoreice
    
    #获取没有ice的dates
    date_columns_ignoreice = [date for date in date_columns if reach_iceflag[date.timetuple().tm_yday-1]!=2]
    # river wse
    wse_df_v2_ignoreice = wse_df_v2[date_columns_ignoreice]#没有ice的水位数据框
    raw_reach_result['points_wse_result_noice'] = wse_df_combined[date_columns_ignoreice] #dataframe
    median_wses = wse_df_v2_ignoreice.apply(lambda row: np.nanmedian(row) if row.count() >= 5 else np.nan, axis=1)
    raw_reach_result['point_median_wse_noice'] = median_wses.tolist()
    raw_reach_result['reach_median_wse_noice'] = median_wses.median()
    wse_fluctuation = wse_df_v2_ignoreice.apply(lambda row: np.nanmax(row)-np.nanmin(row) if row.count() >= 5 else np.nan, axis=1)
    raw_reach_result['point_median_wse_fluct_noice'] = wse_fluctuation.tolist()
    raw_reach_result['reach_median_wse_fluct_noice'] = wse_fluctuation.median()
    # slope result
    raw_reach_result['reach_slope_result'] = reach_slope_df
    raw_reach_result['reach_slope_fluc_dire'] = reach_slope_df.iloc[0].max() - reach_slope_df.iloc[0].min() if reach_slope_df.iloc[0].count()>=10 else np.nan
    raw_reach_result['reach_median_slope_dire'] = reach_slope_df.iloc[0].median() if reach_slope_df.iloc[0].count()>=10 else np.nan
    raw_reach_result['reach_slope_result_noice'] = reach_slope_df[date_columns_ignoreice]
    raw_reach_result['reach_slope_fluc_dire_noice'] = reach_slope_df[date_columns_ignoreice].iloc[0].max() - reach_slope_df[date_columns_ignoreice].iloc[0].min() \
                                                        if reach_slope_df[date_columns_ignoreice].iloc[0].count()>=10 else np.nan
    raw_reach_result['reach_median_slope_dire_noice'] = reach_slope_df[date_columns_ignoreice].iloc[0].median() \
                                                        if reach_slope_df[date_columns_ignoreice].iloc[0].count()>=10 else np.nan
    
    # residuals df
    raw_reach_result['reach_wse_residual'] = residual_df
    raw_reach_result['reach_wse_residual_std'] = np.nanstd(residual_df.values.flatten())

    #求S0（干季坡度~=河床坡度）
    dry_slopes, dry_slopes_ignoreice = [], []
    for date_column in date_columns:
        if date_column.month in extreme_dry_month:
            dry_slopes.append(reach_slope_df.loc[0, date_column])#cm/km
    for date_column in date_columns_ignoreice:
        if date_column.month in extreme_dry_month:
            dry_slopes_ignoreice.append(reach_slope_df.loc[0, date_column])#cm/km
    
    S0 = np.nanmedian(dry_slopes) if (~pd.isna(dry_slopes)).sum() > 3 else np.nan
    S0_ignoreice = np.nanmedian(dry_slopes_ignoreice) if pd.Series(dry_slopes_ignoreice).count() > 3 else np.nan
    raw_reach_result['Slope_0_dire'] = S0
    raw_reach_result['Slope_0_dire_noice'] = S0_ignoreice
    #求相关性
    if pd.Series(np.array(reach_month_wses) - np.array(reach_month_slopes)).count() >= 6:
        s1 = pd.Series(reach_month_wses)
        s2 = pd.Series(reach_month_slopes)
        mask = s1.notna() & s2.notna()
        corr, p_value = pearsonr(s1[mask], s2[mask])
        seasonal_slope_fluct = np.nanmax(reach_month_slopes) - np.nanmin(reach_month_slopes)
        seasonal_median_slope = np.nanmedian(reach_month_slopes)
    else:
        corr = np.nan
        p_value = np.nan
        seasonal_slope_fluct = np.nan
        seasonal_median_slope = np.nan
    if pd.Series(np.array(reach_month_wses_ignoreice) - np.array(reach_month_slopes_ignoreice)).count() >= 5:
        s1 = pd.Series(reach_month_wses_ignoreice)
        s2 = pd.Series(reach_month_slopes_ignoreice)
        mask = s1.notna() & s2.notna()
        corr_ignoreice, p_value_ignoreice = pearsonr(s1[mask], s2[mask])
        seasonal_slope_fluct_ignoreice = np.nanmax(reach_month_slopes_ignoreice) - np.nanmin(reach_month_slopes_ignoreice)
        seasonal_median_slope_ignoreice = np.nanmedian(reach_month_slopes_ignoreice)
    else:
        corr_ignoreice = np.nan
        p_value_ignoreice = np.nan
        seasonal_slope_fluct_ignoreice = np.nan
        seasonal_median_slope_ignoreice = np.nan

    raw_reach_result['wse-slope-corr_dire'] = corr#seasonal
    raw_reach_result['wse-slope-p_dire'] = p_value
    raw_reach_result['wse-slope-corr_dire_noice'] = corr_ignoreice
    raw_reach_result['wse-slope-p_dire_noice'] = p_value_ignoreice
    raw_reach_result['reach_seasonal_slope_fluct_dire'] = seasonal_slope_fluct
    raw_reach_result['reach_seasonal_median_slope_dire'] = seasonal_median_slope
    raw_reach_result['reach_seasonal_slope_fluct_dire_noice'] = seasonal_slope_fluct_ignoreice
    raw_reach_result['reach_seasonal_median_slope_dire_noice'] = seasonal_median_slope_ignoreice
    #求湿季坡度（不包括结冰期）
    wet_season_columns = [item for item in date_columns_ignoreice if (item.month in wet_months)]#全球需要调整
    reach_slope_df_wet = reach_slope_df[wet_season_columns]
    wet_slope = reach_slope_df_wet.iloc[0].median() if reach_slope_df_wet.iloc[0].count() >= 5 else np.nan
    wet_dry_diff = wet_slope - S0_ignoreice
    wet_dry_diff_intensity = wet_dry_diff/abs(S0_ignoreice)*100
    raw_reach_result['reach_wet_slope_dire_noice'] = wet_slope
    raw_reach_result['reach_w-d_diff_percentage_dire_noice'] = wet_dry_diff_intensity

    # 计算湿季相关性
    temp_month_wses = [item for idx, item in enumerate(reach_month_wses_ignoreice) if (idx+1) not in extreme_dry_month]
    temp_month_slopes = [item for idx, item in enumerate(reach_month_slopes_ignoreice) if (idx+1) not in extreme_dry_month]#7*1
    if pd.Series(np.array(temp_month_wses) - np.array(temp_month_slopes)).count() >= 5:
        s1 = pd.Series(temp_month_wses)
        s2 = pd.Series(temp_month_slopes)
        mask = s1.notna() & s2.notna()
        corr_ignoreice, p_value_ignoreice = pearsonr(s1[mask], s2[mask])
    else:
        corr_ignoreice = np.nan
        p_value_ignoreice = np.nan
    raw_reach_result['wet_corr_dire_noice'] = corr_ignoreice
    raw_reach_result['wet_p_dire_noice'] = p_value_ignoreice
    # # 计算宽度和水位相关性
    # corr, p_value = cal_corr_and_p(reach_month_wses_ignoreice, reach_month_widths_ignoreice, 5)
    # raw_reach_result['width-wse-corr_dire_noice'] = corr
    # raw_reach_result['width-wse-p_dire_noice'] = p_value
    # # estimate the river depth (elevation)
    # bathymetry_result = estimate_bathymetry(reach_month_widths_ignoreice, reach_month_wses_ignoreice, 5, id_row, reach_id, reach_width)
    # raw_reach_result['bathymetry_info_dire_noice_bymonth'] = bathymetry_result

    #####----------------------------------------------------------- # 计算点尺度坡度(point_slope_df) -----------------------------------------------------------
    point_slope_df = wse_df_combined.copy()
    point_slope_df.loc[:, date_columns] = np.nan
    hw = 2
    reference_number = 3
    for date_column in date_columns:
        selected_column = wse_df_v2.loc[distance_index, date_column]
        for j in range(len(distance_index)):
            idx_lo = max(0, j-hw)
            idx_hi = min(len(distance_index), j+hw+1)
            d_neigh = distance_index[idx_lo: idx_hi]#m
            wse_neigh = selected_column[distance_index[idx_lo: idx_hi]]

            ok =  ~pd.isna(wse_neigh)
            if ok.sum()>=reference_number:#4->3
                d_ok = np.array(d_neigh)[ok.values]#array
                wse_ok = wse_neigh[ok]#series
                d0 = pd.Series(d_ok-d_ok.mean(), index=wse_ok.index)
                X = sm.add_constant(d0)
                rlm = sm.RLM(wse_ok, X, M=sm.robust.norms.HuberT()).fit(maxiter=1000)
                slope = rlm.params.iloc[1]
                point_slope_df.at[distance_index[j], date_column] = slope*1000*100 #m/m->cm/km
    
    # filter slope anomalies    
    for dis in distance_index:
        dis_values = point_slope_df.loc[dis, date_columns]
        dis_values_median = dis_values.abs().median()
        if pd.isna(dis_values_median):
            continue

        temp_fluc = np.nanpercentile(dis_values.abs(), 85)-np.nanpercentile(dis_values.abs(), 15)
        if reach_slope != 0:
            anomaly_mask = (dis_values.abs() > dis_values_median*10) | (dis_values.abs() > abs(reach_slope)*2) | \
                            (dis_values.abs() > dis_values_median+temp_fluc*1.5)
        else:
            anomaly_mask = (dis_values.abs() > dis_values_median*10) | \
                            (dis_values.abs() > dis_values_median+temp_fluc*1.5)
            
        dis_values[anomaly_mask] = np.nan
        point_slope_df.loc[dis, date_columns] = dis_values

    # #坡度时空滤波
    # point_slope_df = filter_on_reach(point_slope_df, mode='slope')
    # #print(f'Slope count: {item['point_slope_result'][date_columns].count().sum()} -> {point_slope_df[date_columns].count().sum()}')
    raw_reach_result['point_slope_result'] = point_slope_df
    raw_reach_result['point_slope_result_noice'] = point_slope_df[date_columns_ignoreice] #dataframe
    #calculate slope fluctuation
    point_slope_df_v2 = point_slope_df[date_columns]
    median_slopes = point_slope_df_v2.apply(lambda row: np.nanmedian(row) if row.count() >= 5 else np.nan, axis=1)
    slope_fluc = point_slope_df_v2.apply(lambda row: np.nanmax(row)-np.nanmin(row) if row.count() >= 5 else np.nan, axis=1)
    raw_reach_result['point_median_slope'] = median_slopes.tolist()
    raw_reach_result['point_slope_fluc'] = slope_fluc.tolist()

    temp_date_slopes = point_slope_df_v2.apply(lambda col: col.median() if col.count()>=3 else np.nan, axis=0)
    raw_reach_result['reach_slope_fluc_point'] = temp_date_slopes.max() - temp_date_slopes.min() if temp_date_slopes.count()>=10 else np.nan
    raw_reach_result['reach_median_slope_point'] = temp_date_slopes.median() if temp_date_slopes.count()>=10 else np.nan
    temp_date_slopes_ignoreice = point_slope_df_v2[date_columns_ignoreice].apply(lambda col: col.median() if col.count()>=3 else np.nan, axis=0)
    raw_reach_result['reach_slope_fluc_point_noice'] = temp_date_slopes_ignoreice.max() - temp_date_slopes_ignoreice.min() \
                                                        if temp_date_slopes_ignoreice.count()>=10 else np.nan
    raw_reach_result['reach_median_slope_point_noice'] = temp_date_slopes_ignoreice.median() \
                                                        if temp_date_slopes_ignoreice.count()>=10 else np.nan

    #计算point版本的月水位和坡度
    months_slopes, months_wses = [], []
    months_slopes_ignoreice, months_wses_ignoreice = [], []
    for month in np.arange(1,13):
        selected_date = [item for item in date_columns if item.month == month]
        selected_df = point_slope_df_v2.loc[:, selected_date]
        non_nan_count = selected_df.count().sum()
        if non_nan_count>=10:
            month_median_value = selected_df.median(axis=None)
        else:
            month_median_value = np.nan
        months_slopes.append(month_median_value)
        selected_df = wse_df_v2.loc[:, selected_date]
        non_nan_count = selected_df.count().sum()
        if non_nan_count>=10:
            month_median_value = selected_df.median(axis=None)
        else:
            month_median_value = np.nan
        months_wses.append(month_median_value)
        # ignore ice
        selected_date = [date for date in date_columns if (date.month==month) & (reach_iceflag[date.timetuple().tm_yday-1]!=2)]
        selected_df = point_slope_df_v2.loc[:, selected_date]
        non_nan_count = selected_df.count().sum()
        if non_nan_count>=10:
            month_median_value = selected_df.median(axis=None)
        else:
            month_median_value = np.nan
        months_slopes_ignoreice.append(month_median_value)
        selected_df = wse_df_v2.loc[:, selected_date]
        non_nan_count = selected_df.count().sum()
        if non_nan_count>=10:
            month_median_value = selected_df.median(axis=None)
        else:
            month_median_value = np.nan
        months_wses_ignoreice.append(month_median_value)
    raw_reach_result['reach_month_wse_point'] = months_wses
    raw_reach_result['reach_month_slope_point'] = months_slopes
    raw_reach_result['reach_month_wse_point_noice'] = months_wses_ignoreice
    raw_reach_result['reach_month_slope_point_noice'] = months_slopes_ignoreice

    #求S0_point（干季坡度~=河床坡度）
    dry_slopes, dry_slopes_ignoreice = [], []
    for date_column in date_columns:
        if date_column.month in extreme_dry_month:
            selected_column = point_slope_df_v2.loc[:, date_column]
            if selected_column.count() >= 3:
                dry_slopes.append(selected_column.median())#cm/km
    for date_column in date_columns_ignoreice:
        if date_column.month in extreme_dry_month:
            selected_column = point_slope_df_v2.loc[:, date_column]
            if selected_column.count() >= 3:
                dry_slopes_ignoreice.append(selected_column.median())#cm/km

    S0 = np.nanmedian(dry_slopes) if (~pd.isna(dry_slopes)).sum() > 3 else np.nan
    S0_ignoreice = np.nanmedian(dry_slopes_ignoreice) if pd.Series(dry_slopes_ignoreice).count() > 3 else np.nan
    raw_reach_result['Slope_0_point'] = S0
    raw_reach_result['Slope_0_point_noice'] = S0_ignoreice

    #求相关性
    if pd.Series(np.array(months_wses) - np.array(months_slopes)).count() >= 6:
        s1 = pd.Series(months_wses)
        s2 = pd.Series(months_slopes)
        mask = s1.notna() & s2.notna()
        corr, p_value = pearsonr(s1[mask], s2[mask])
        seasonal_slope_fluct = np.nanmax(months_slopes) - np.nanmin(months_slopes)
        seasonal_median_slope = np.nanmedian(months_slopes)
    else:
        corr = np.nan
        p_value = np.nan
        seasonal_slope_fluct = np.nan
        seasonal_median_slope = np.nan
    if pd.Series(np.array(months_wses_ignoreice) - np.array(months_slopes_ignoreice)).count() >= 5:
        s1 = pd.Series(months_wses_ignoreice)
        s2 = pd.Series(months_slopes_ignoreice)
        mask = s1.notna() & s2.notna()
        corr_ignoreice, p_value_ignoreice = pearsonr(s1[mask], s2[mask])
        seasonal_slope_fluct_ignoreice = np.nanmax(months_slopes_ignoreice) - np.nanmin(months_slopes_ignoreice)
        seasonal_median_slope_ignoreice = np.nanmedian(months_slopes_ignoreice)
    else:
        corr_ignoreice = np.nan
        p_value_ignoreice = np.nan
        seasonal_slope_fluct_ignoreice = np.nan
        seasonal_median_slope_ignoreice = np.nan

    raw_reach_result['wse-slope-corr_point'] = corr
    raw_reach_result['wse-slope-p_point'] = p_value
    raw_reach_result['wse-slope-corr_point_noice'] = corr_ignoreice
    raw_reach_result['wse-slope-p_point_noice'] = p_value_ignoreice
    raw_reach_result['reach_seasonal_slope_fluct_point'] = seasonal_slope_fluct
    raw_reach_result['reach_seasonal_median_slope_point'] = seasonal_median_slope
    raw_reach_result['reach_seasonal_slope_fluct_point_noice'] = seasonal_slope_fluct_ignoreice
    raw_reach_result['reach_seasonal_median_slope_point_noice'] = seasonal_median_slope_ignoreice
    #求湿季坡度（不包括结冰期）
    point_slope_df_wet = point_slope_df_v2[wet_season_columns]
    wet_slope = point_slope_df_wet.median(axis=None) if point_slope_df_wet.count().sum() >= 15 else np.nan
    wet_dry_diff = wet_slope - S0_ignoreice
    wet_dry_diff_intensity = wet_dry_diff/abs(S0_ignoreice)*100
    raw_reach_result['reach_wet_slope_point_noice'] = wet_slope
    raw_reach_result['reach_w-d_diff_percentage_point_noice'] = wet_dry_diff_intensity
    # 保存干湿季坡度 dataframe
    dry_season_columns = [item for item in date_columns if item not in wet_season_columns]
    point_slope_df_dry = point_slope_df_v2[dry_season_columns]
    raw_reach_result['point_slope_result_wet'] = point_slope_df_wet
    raw_reach_result['point_slope_result_dry'] = point_slope_df_dry

    #只计算非干季的相关系数
    temp_month_wses = [item for idx, item in enumerate(months_wses_ignoreice) if (idx+1) not in extreme_dry_month] # not in extreme dry months
    temp_month_slopes = [item for idx, item in enumerate(months_slopes_ignoreice) if (idx+1) not in extreme_dry_month]#7*1
    if pd.Series(np.array(temp_month_wses) - np.array(temp_month_slopes)).count() >= 5:
        s1 = pd.Series(temp_month_wses)
        s2 = pd.Series(temp_month_slopes)
        mask = s1.notna() & s2.notna()
        corr_ignoreice, p_value_ignoreice = pearsonr(s1[mask], s2[mask])
    else:
        corr_ignoreice = np.nan
        p_value_ignoreice = np.nan
    raw_reach_result['wet_corr_point_noice'] = corr_ignoreice
    raw_reach_result['wet_p_point_noice'] = p_value_ignoreice
    # # 计算宽度和水位相关性
    # corr, p_value = cal_corr_and_p(months_wses_ignoreice, reach_month_widths_ignoreice, 5)
    # raw_reach_result['width-wse-corr_point_noice'] = corr
    # raw_reach_result['width-wse-p_point_noice'] = p_value
    # # estimate the river depth (elevation)
    # bathymetry_result = estimate_bathymetry(reach_month_widths_ignoreice, months_wses_ignoreice, 5, id_row, reach_id, reach_width)
    # raw_reach_result['bathymetry_info_point_noice_bymonth'] = bathymetry_result

    # # merge width and wse results, 合并水位和河宽dataframe
    # width_dynamics = raw_reach_result['reach_width_result'] #dataframe
    # width_wse_result = pd.concat([wse_df_v2_ignoreice, width_dynamics], axis=0) # only including datetime objs
    # raw_reach_result['width-wse-result'] = width_wse_result

    # widths_series = np.array(width_wse_result.loc['width'].values)
    # wse_rows = width_wse_result.loc[wse_df_v2_ignoreice.index] # df
    # wse_series = np.array(wse_rows.apply(lambda column: np.nanmedian(column) if column.count() >= 3 else np.nan, axis=0).values)
    # # using all point
    # bathymetry_result = estimate_bathymetry(widths_series, wse_series, 10, id_row, reach_id, reach_width)
    # raw_reach_result['bathymetry_info_noice_bypoint'] = bathymetry_result

    # 写入日志
    log_text = (f'【{id_row}-{reach_id}】\n'
           f'Monthly wses dire (no ice): {reach_month_wses_ignoreice}\n'
           f'Monthly slope dire (no ice): {reach_month_slopes_ignoreice}\n'
        #    f'Monthly widths dire (no ice): {reach_month_widths_ignoreice}\n'
           f'WSE-Slope Corr dire (no ice): {raw_reach_result['wse-slope-corr_dire_noice']:.2f}\n'
        #    f'WSE-Width Corr dire (no ice): {raw_reach_result['width-wse-corr_dire_noice']:.2f}\n'
           f'Monthly wses point (no ice): {months_wses_ignoreice}\n'
           f'Monthly slope point (no ice): {months_slopes_ignoreice}\n'
           f'WSE-Slope Corr point (no ice): {raw_reach_result['wse-slope-corr_point_noice']:.2f}\n'
        #    f'WSE-Width Corr point (no ice): {raw_reach_result['width-wse-corr_point_noice']:.2f}'
           )
    logging.info(log_text)
    logging.info(f'【{id_row}-{reach_id}】 processed completed! (second calculation)')

    return raw_reach_result


def Monto_Calro_simulation(args):
    # update WSS result based on refined point_wse_df
    id_row, raw_reach_result, constant_params, wet_season_ds, monto_info = args # normally, error_mean and error_std = 0
    error_mean = monto_info['error_mean']
    total_error_std = monto_info['total_error_std']
    monto_count = monto_info['monto_count']
    use_fixed_random_error = monto_info['use_fixed_random_error']
    use_sys_error = monto_info['use_sys_error']

    if use_fixed_random_error:
        reach_random_std = monto_info['reach_random_std']
    else:
        reach_random_std = raw_reach_result['reach_wse_residual_std']

    nc_iceflags = constant_params['nc_iceflags']
    nc_reachids = constant_params['nc_reachids']
    log_saved_path = constant_params['log_saved_path']

    reach_id = raw_reach_result['reach_id']
    reach_lon = raw_reach_result['reach_lon']
    reach_lat = raw_reach_result['reach_lat']
    reach_width = raw_reach_result['reach_width']
    reach_slope = raw_reach_result['reach_slope']# cm/km
    # reach_month_widths_ignoreice = raw_reach_result['reach_month_width_dire_noice']

    setup_worker_logging(log_saved_path)
    months = np.arange(1,13)

    logging.info(f"【{id_row}-{reach_id}】Starting processing reach (second calculation)")

    #计算干湿季
    lon_idx = np.argmin(np.abs(wet_season_ds['lon'].values - reach_lon))
    lat_idx = np.argmin(np.abs(wet_season_ds['lat'].values - reach_lat))
    start_wet_month = wet_season_ds['start_month'].values[lat_idx, lon_idx]
    end_wet_month = wet_season_ds['end_month'].values[lat_idx, lon_idx]

    if start_wet_month == 1:
        extreme_dry_month = [7, 8, 9, 10, 11]
    elif start_wet_month <= 6:
        extreme_dry_month = months[:start_wet_month-2].tolist() + months[end_wet_month+1:].tolist()
    else:
        extreme_dry_month = months[start_wet_month-7:start_wet_month-2].tolist()

    if start_wet_month <= 8:
        wet_months = np.arange(start_wet_month, end_wet_month+1).tolist()
    else:
        wet_months = months[start_wet_month-1:].tolist() + months[:end_wet_month].tolist()
    
    #获取结冰信息
    reach_iceflag = update_iceflag_main(nc_iceflags, reach_id, nc_reachids, reach_lat)#[366]
    slope_flu_list = []
    slope_cv_list = []
    slope_corr_list = []
    slope_list = []
    slope_mean_list = []
    slope_median_list = []
    
    # update wse result
    wse_df_combined_raw = raw_reach_result['points_wse_result'] #include non-date columns
    
    # add simulated error for wse_df_combined, sensitivity test
    for mono_i in range(monto_count):
        wse_df_combined = add_simulated_error(wse_df_combined_raw, error_mean, total_error_std, reach_random_std, use_sys_error)

        date_columns = [c for c in wse_df_combined.columns if isinstance(c, datetime.datetime)]
        wse_df_v2 = wse_df_combined[date_columns]#只保留水位数据, columns only contain datetime objects
        distance_index = wse_df_combined.index
    
        #####----------------------------------------------------------- # 计算reach尺度坡度(dire_slope) -----------------------------------------------------------
        reach_slope_df = pd.DataFrame({}, columns=date_columns)
        reach_slope_df.loc[0] = np.nan#记录坡度
        reach_slope_df.loc[1] = np.nan#记录水面线开口
        reach_slope_df.loc[2] = np.nan#记录水位
        #reach_slope_df.loc[2] = np.nan#开口的显著性
        for date_column in date_columns:
            selected_column = wse_df_v2.loc[:, date_column]
            selected_column = selected_column.dropna()
            if selected_column.count() >= 4:
                #保存水位
                reach_slope_df.loc[2, date_column] = selected_column.median()

                d0=pd.Series(selected_column.index, index=selected_column.index)
                X = sm.add_constant(d0)
                #计算水面坡度
                rlm = sm.RLM(selected_column, X, M=sm.robust.norms.HuberT()).fit(maxiter=1000)
                slope = rlm.params.iloc[1]
                reach_slope_df.loc[0, date_column] = slope*1000*100#cm/km
                #求一下水面线开口
                d2 = d0**2
                X2 = pd.concat([d0, d2], axis=1)
                X2 = sm.add_constant(X2)
                rlm2 = sm.RLM(selected_column, X2, M=sm.robust.norms.HuberT()).fit(maxiter=1000)
                a2 = rlm2.params.iloc[2]#x2的系数
                reach_slope_df.loc[1, date_column] = a2

        #将上述结果转化为月尺度水位+坡度
        #包括忽略结冰
        reach_month_wses = []
        reach_month_slopes = []
        reach_month_a2 = []
        reach_month_wses_ignoreice = []
        reach_month_slopes_ignoreice = []
        reach_month_a2_ignoreice = []

        for month in np.arange(1,13):
            month_ok = [date for date in date_columns if date.month==month]
            month_wse = reach_slope_df[month_ok].iloc[2]
            month_slope = reach_slope_df[month_ok].iloc[0]
            month_a2 = reach_slope_df[month_ok].iloc[1]#Series
            mask = ~pd.isna(month_slope)

            month_ok_ignoreice = [date for date in date_columns if (date.month==month) & (reach_iceflag[date.timetuple().tm_yday-1]!=2)]
            month_wse_ignoreice = reach_slope_df[month_ok_ignoreice].iloc[2]
            month_slope_ignoreice = reach_slope_df[month_ok_ignoreice].iloc[0]
            month_a2_ignoreice = reach_slope_df[month_ok_ignoreice].iloc[1]#Series
            mask_ignoreice = ~pd.isna(month_slope_ignoreice)

            if mask.sum() >= 2:
                zscore_logic = (abs(stats.zscore(month_slope, nan_policy='omit'))>3) | (abs(stats.zscore(month_wse, nan_policy='omit'))>3)
                month_slope[zscore_logic] = np.nan
                reach_month_slopes.append(month_slope.median())

                month_a2[zscore_logic] = np.nan
                reach_month_a2.append(np.nanmedian(month_a2))

                month_wse[zscore_logic] = np.nan
                reach_month_wses.append(np.nanmedian(month_wse))
            else:
                reach_month_slopes.append(np.nan)
                reach_month_a2.append(np.nan)
                reach_month_wses.append(np.nan)
            
            if mask_ignoreice.sum() >= 2:
                zscore_logic = (abs(stats.zscore(month_slope_ignoreice, nan_policy='omit'))>3) | (abs(stats.zscore(month_wse_ignoreice, nan_policy='omit'))>3)
                month_slope_ignoreice[zscore_logic] = np.nan
                reach_month_slopes_ignoreice.append(month_slope_ignoreice.median())

                month_a2_ignoreice[zscore_logic] = np.nan
                reach_month_a2_ignoreice.append(np.nanmedian(month_a2_ignoreice))

                month_wse_ignoreice[zscore_logic] = np.nan
                reach_month_wses_ignoreice.append(np.nanmedian(month_wse_ignoreice))
            else:
                reach_month_slopes_ignoreice.append(np.nan)
                reach_month_a2_ignoreice.append(np.nan)
                reach_month_wses_ignoreice.append(np.nan)
        
        #获取没有ice的dates
        date_columns_ignoreice = [date for date in date_columns if reach_iceflag[date.timetuple().tm_yday-1]!=2]
        # slope result
        reach_slope_fluc_dire_noice = reach_slope_df[date_columns_ignoreice].iloc[0].max() - reach_slope_df[date_columns_ignoreice].iloc[0].min() \
                                                            if reach_slope_df[date_columns_ignoreice].iloc[0].count()>=10 else np.nan
        reach_median_slope_dire_noice = reach_slope_df[date_columns_ignoreice].iloc[0].median() \
                                                            if reach_slope_df[date_columns_ignoreice].iloc[0].count()>=10 else np.nan
        reach_mean_slope_dire_noice = reach_slope_df[date_columns_ignoreice].iloc[0].mean() \
                                                            if reach_slope_df[date_columns_ignoreice].iloc[0].count()>=10 else np.nan
        reach_slope_cv = np.nanstd(reach_slope_df[date_columns_ignoreice].iloc[0])/abs(reach_mean_slope_dire_noice)*100 \
                                                            if (reach_slope_df[date_columns_ignoreice].iloc[0].count()>=10) & (reach_mean_slope_dire_noice!=0) else np.nan
        
        slope_flu_list.append(reach_slope_fluc_dire_noice)
        slope_cv_list.append(reach_slope_cv)
        slope_mean_list.append(reach_mean_slope_dire_noice)
        slope_median_list.append(reach_median_slope_dire_noice) # for S time series
        slope_list.append(reach_slope_df[date_columns_ignoreice].iloc[0].values)

        #求相关性
        if pd.Series(np.array(reach_month_wses_ignoreice) - np.array(reach_month_slopes_ignoreice)).count() >= 5:
            s1 = pd.Series(reach_month_wses_ignoreice)
            s2 = pd.Series(reach_month_slopes_ignoreice)
            mask = s1.notna() & s2.notna()
            corr_ignoreice, p_value_ignoreice = pearsonr(s1[mask], s2[mask])
            seasonal_slope_fluct_ignoreice = np.nanmax(reach_month_slopes_ignoreice) - np.nanmin(reach_month_slopes_ignoreice)
            seasonal_median_slope_ignoreice = np.nanmedian(reach_month_slopes_ignoreice)
        else:
            corr_ignoreice = np.nan
            p_value_ignoreice = np.nan
            seasonal_slope_fluct_ignoreice = np.nan
            seasonal_median_slope_ignoreice = np.nan

        slope_corr_list.append(corr_ignoreice)

    # 写入日志
    log_text = (f'【{id_row}-{reach_id}】Monto Carlo\n'
        f'Raw fluctuation: {raw_reach_result['reach_slope_fluc_dire_noice']:.2f} cm/km (std: {np.nanstd(slope_flu_list)})\n'
        f'WSS fluctuation: {slope_flu_list}\n'
        f'Raw CV: {raw_reach_result['slope_cv_dire_noice']:.2f} % (std: {np.nanstd(slope_cv_list)})\n'
        f'WSS CV: {slope_cv_list}\n'
        f'Raw corr: {raw_reach_result['wse-slope-corr_dire_noice']:.2f} (std: {np.nanstd(slope_corr_list)})\n'
        f'WSE-WSS corr: {slope_corr_list}\n'
        )
    logging.info(log_text)

    raw_reach_result['slope_flu_monto_list'] = slope_flu_list
    raw_reach_result['slope_cv_monto_list'] = slope_cv_list
    raw_reach_result['slope_corr_monto_list'] = slope_corr_list
    raw_reach_result['median_slope_flu_monto'] = np.nanmedian(slope_flu_list)
    raw_reach_result['median_slope_cv_monto'] = np.nanmedian(slope_cv_list)
    raw_reach_result['median_slope_corr_monto'] = np.nanmedian(slope_corr_list)

    raw_reach_result['slope_list'] = slope_list
    raw_reach_result['slope_mean_list'] = slope_mean_list
    raw_reach_result['slope_median_list'] = slope_median_list

    return raw_reach_result
