import rasterio
import numpy as np
import geopandas as gpd
from shapely.geometry import Point
from scipy.stats import norm
from scipy.ndimage import label
from scipy.spatial import cKDTree
from geopy.distance import geodesic
from rasterio.features import rasterize
from pathlib import Path
from skimage.morphology import skeletonize
import numpy as np
import rasterio
from collections import deque
import os

from raster_input import BaseClipper,TiffClipper
from raster_mask import RasterMaskBase, DefaultMasker
def export_full_size_mask_tif(output_path: str,
                               final_mask: np.ndarray,
                               water_transform,
                               original_tif_path: str):
    """
    导出恢复到原始大小的掩膜
    """
    with rasterio.open(original_tif_path) as src:
        original_transform = src.transform
        original_shape = (src.height, src.width)
        
        # 计算偏移量，计算final_mask左上角在src中的位置
        row_offset, col_offset = rasterio.transform.rowcol(
            original_transform,
            water_transform.c,# final_mask左上角x坐标
            water_transform.f,# final_mask左上角y坐标
        )
        
        # 创建完整大小的掩膜
        full_mask = np.zeros(original_shape, dtype=np.uint8)
        
        # 放置数据
        row_end = min(row_offset + final_mask.shape[0], original_shape[0])
        col_end = min(col_offset + final_mask.shape[1], original_shape[1])
        full_mask[row_offset:row_end, col_offset:col_end] = \
            final_mask[:row_end-row_offset, :col_end-col_offset]
        
        # 保存
        profile = src.meta.copy()
        profile.update({
            "driver": "GTiff",
            "dtype": rasterio.uint8,
            "count": 1,
            "compress": "LZW",
            "nodata": 0
        })
        
        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(full_mask, 1)

def export_candidate_mask_tif(output_path: str,
                              candidate_mask: np.ndarray,
                              transform,
                              meta: dict,dt=rasterio.uint8):
    profile = meta.copy()
    profile.update({
        "driver": "GTiff",
        "dtype": rasterio.uint8,
        "count": 1,
        "height": candidate_mask.shape[0],
        "width": candidate_mask.shape[1],
        "transform": transform,
        "compress": "LZW",
        "nodata": 0  # 0/1 掩膜；若你希望 NoData 分离，可改成 255 并把掩膜背景设为 255
    })
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(candidate_mask.astype(np.uint8), 1)
def GetWidthCurve(nc_path,reach_series,river_link_gdf,river_bound_gdf,target_reach_id:int,
                        RasterInput:BaseClipper=TiffClipper(),
                        RasterMasker:RasterMaskBase=DefaultMasker(),save_final_mask=True):
    data_dict, water_transform, meta, candidate_mask=RasterMasker.process_mask(nc_path,river_bound_gdf,target_reach_id,RasterInput)#raster does not intersect with reach
    if data_dict is None:
        return None,None
    """
        Step 1: 提取与先验河道范围内, 4连通的所有水体。存在river_mask中，连通性处理
    """
    link_gdf = river_link_gdf #只包含target_reach_id的 link polygon数据

    link_geom = link_gdf.to_crs(meta["crs"]).geometry.union_all() #geometry

    rows, cols = np.where(candidate_mask)
    xs, ys = rasterio.transform.xy(water_transform, rows, cols, offset="center")
    points = gpd.GeoSeries([Point(x, y) for x, y in zip(xs, ys)], crs=meta["crs"]) #point?

    inside_link = points.within(link_geom)
    seeds_mask = np.zeros(candidate_mask.shape, dtype=bool)
    seeds_mask[rows[inside_link], cols[inside_link]] = True

    structure = np.array([[0, 1, 0],
                        [1, 1, 1], 
                        [0, 1, 0]], dtype=int)
    labeled, nlabels = label(candidate_mask, structure=structure) #给每个连通区域分配唯一的标签号
    river_mask = np.isin(labeled, np.unique(labeled[seeds_mask]))
    # export_candidate_mask_tif(f"{nc_path.replace('.nc',f'_mask.tif')}",river_mask,water_transform,meta)
    
    """
        Step 2: 计算river_mask中每个像元到SWORD哪个点最近(SWORD点间距30~40 m)
    """
    orig_gdf = gpd.GeoDataFrame([reach_series]).set_crs('EPSG:4326')  # WGS84
    # if orig_gdf.empty:
    #     raise ValueError(f"No feature found with reach_id={target_reach_id} in {river_path}")
    orig_gdf = orig_gdf.to_crs(meta["crs"])
    line = None
    for geom in orig_gdf.geometry:
        if geom.geom_type == "LineString":
            line = geom
            break
    if line is None:
        raise ValueError("orig_gdf 中没有 LineString")
    coords = list(line.coords)           # 按折线顺序的顶点列表
    points_arr = np.array(coords)        # (n_points, 2)
    rows_river, cols_river = np.where(river_mask)
    xs_r, ys_r = rasterio.transform.xy(water_transform, rows_river, cols_river, offset="center")

    kdtree = cKDTree(points_arr) # KDTree 加速最近邻，得到每个栅格点对应的顶点索引（从0开始）
    dists, idxs = kdtree.query(np.c_[xs_r, ys_r])   # idxs -> 顶点索引数组，长度 = 栅格点数

    """
        Step 3: 连通湖初筛。计算river_mask中每个像元到河道中心的路径上, 是否有非水, 如果有的话是连通湖。
        发现存在另一种情况: 观测河道与先验位置偏离过大, 导致被认为是连通湖。因此如果探测到非水, 仍然继续走, 如果遇到了内部的水, 说明排除这种情况;
        如果走完了内部还没遇到水, 说明是河道位置偏移
        输出到connect_mask
    """
    sort_idx = np.argsort(dists) # 注意这里的排序，后面不能轻易换位置，所有的下标都是在river_mask中的像元
    
    step_size = abs(water_transform.a)
    rows_river, cols_river, idxs,dists = rows_river[sort_idx], cols_river[sort_idx], idxs[sort_idx],dists[sort_idx]
    xs_p, ys_p = points_arr[:, 0], points_arr[:, 1] # SWORD points
    id_invers=np.zeros_like(river_mask,dtype=int)
    for j, (r, c) in enumerate(zip(rows_river, cols_river)):
        id_invers[r,c]=j # 快速下标映射
    connect_mask = np.zeros_like(river_mask, dtype=bool)
    prior_river_mask = rasterize(
        [(link_geom, 1)],
        out_shape=river_mask.shape,
        transform=water_transform,
        fill=0,
        dtype=np.uint8
    ).astype(bool)# 基于先验河宽得到的严格缓冲区
    angles = np.deg2rad(np.linspace(-25, 25, 11))  # ±25°，共11个角度
    rot_mats = [np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) for a in angles]
    max_steps=100 # 肯定不超过10000 m
    for r, c, idx in zip(rows_river, cols_river, idxs):
        assert river_mask[r, c], f"Unexpected non-water pixel at {(r, c)}"

        # 如果在先验河道掩膜中 → 直接保留
        if prior_river_mask[r, c]:
            connect_mask[r, c] = True
            continue
        cx, cy = xs_p[idx], ys_p[idx]  # SWORD 点
        x, y = rasterio.transform.xy(water_transform, r, c, offset="center")  # 栅格中心点
        dir_vec = np.array([cx - x, cy - y], dtype=float) # 中心线方向
        norm = np.linalg.norm(dir_vec)
        if norm == 0:
            continue # what happened ?
        dir_vec /= norm

        success = False
        for rot in rot_mats: # 尝试旋转至多25°
            dvec = rot @ dir_vec  # 旋转
            dvec /= np.linalg.norm(dvec)
            meet_non_water=False
            into_prior_mask=False
            for step in range(1, max_steps + 1):
                # 沿方向步进（100 m 一步）
                x_new = x + dvec[0] * step * step_size
                y_new = y + dvec[1] * step * step_size
                rr, cc = rasterio.transform.rowcol(water_transform, x_new, y_new)
                if rr < 0 or rr >= river_mask.shape[0] or cc < 0 or cc >= river_mask.shape[1]:
                    break # 走过了
                if not connect_mask[rr, cc]:
                    meet_non_water=True # 遇到过非水
                if prior_river_mask[rr, cc]:
                    into_prior_mask=True
                    if connect_mask[rr, cc]:
                        # 内部有水, 那么直接结束循环
                        if not meet_non_water:
                            # 一直走的水路, 很好
                            success=True
                        break
                else:
                    if into_prior_mask:
                        # 之前进去了, 又出来了，都没遇见水, 这说明里面没有河道, 放行
                        success = True
                        break
            if success:
                break
        if success: # 成功找到连续路径
            connect_mask[r, c] = True
    connect_mask=connect_mask.astype(np.uint8)
    # export_candidate_mask_tif(f"{nc_path.replace('.nc',f'_connect_mask.tif')}",connect_mask,water_transform,meta)
    # print(f"方向一致性筛除完成：{connect_mask.sum()} / {river_mask.sum()}")
    if np.sum(connect_mask)<10:
        return None,None # 没有东西

    """
        Step 4:骨架优化
        对connect_mask直接骨架化得到skeleton_mask
        skeleton_core是骨架中严格贴合SWORD中心线的, 但存在遗漏
        skeleton_final是skeleton_core及其最短路上的骨架, 是最终被保留的位置
    """
    skeleton_mask = skeletonize(connect_mask > 0)
    # export_candidate_mask_tif(f"{nc_path.replace('.nc',f'_skeleton.tif')}",skeleton_mask.astype(np.uint8),water_transform,meta)
    sword2skeleton_min=np.full_like(xs_p,np.inf,dtype=float)
    for r, c, idx, dist_m in zip(rows_river, cols_river, idxs, dists):
        if not skeleton_mask[r,c]:
            continue
        sword2skeleton_min[idx]=min(sword2skeleton_min[idx],dist_m)
    reach_len=orig_gdf["reach_len"].iloc[0]  # 应该只有一个匹配的记录
    reach_itv=reach_len/len(xs_p)
    range_smooth=int(200//reach_itv)+1 # 200 m平滑
    sk_min=np.zeros_like(sword2skeleton_min,dtype=float)
    for i in range(len(xs_p)):
        left_id=max(0,i-range_smooth)
        right_id=min(len(xs_p),i+range_smooth+1)
        sk_min[i]=np.min(sword2skeleton_min[left_id:right_id]) #得到平滑后先验和栅格的中心线差距
    skeleton_core = np.zeros_like(river_mask, dtype=bool)
    id_core=[] #记录core的编号
    for j, (r, c, idx, dist_m) in enumerate(zip(rows_river, cols_river, idxs, dists)):
        if skeleton_mask[r,c] and dist_m<=100+sk_min[idx]:
            skeleton_core[r,c]=True # 很严格, 这个骨架肯定是河道中心线, 但是不一定涵盖完全
            id_core.append(j)
    # export_candidate_mask_tif(nc_path.replace('.nc', '_core_skeleton.tif'), skeleton_core, water_transform, meta)
    bfs_dist=np.zeros((len(id_core),len(rows_river)),dtype=int)
    bfs_mark=np.zeros_like(river_mask, dtype=int)
    dirs8 = [(-1,-1), (-1,0), (-1,1),
            ( 0,-1),          ( 0,1),
            ( 1,-1), ( 1,0), ( 1,1)]# 8连通方向
    for j in range(len(id_core)):
        # 通过多次BFS，得到只考虑骨架的8连通最短路
        start_id=id_core[j]
        
        # 初始化队列
        q = deque()
        q.append(start_id)
        r0, c0 = rows_river[start_id], cols_river[start_id]
        bfs_mark[r0, c0] = j + 1  # 标记为当前核心编号

        while q:
            cur_id = q.popleft()
            r,c=rows_river[cur_id], cols_river[cur_id]
            new_d=bfs_dist[j,cur_id]+1
            for dr, dc in dirs8:
                nr, nc = r + dr, c + dc
                if nr < 0 or nc < 0 or nr >= river_mask.shape[0] or nc >= river_mask.shape[1]:
                    continue
                if not skeleton_mask[nr,nc]:
                    # 只通过骨架进行bfs
                    continue
                if bfs_mark[nr, nc] == j + 1:
                    continue  # 当前BFS已经访问过
                # 更新距离、入队
                idx_next=id_invers[nr,nc]
                bfs_dist[j, idx_next] = new_d
                bfs_mark[nr, nc] = j + 1
                q.append(idx_next)
    skeleton_final=np.zeros_like(river_mask, dtype=bool)
    for i in range(len(rows_river)):# 找到对应河流中心线的骨架
        r,c=rows_river[i], cols_river[i]
        if not skeleton_mask[r,c]:
            continue
        ok_flag=False
        if skeleton_core[r,c]:
            ok_flag=True
            # 这一步是为了节省时间，多数骨架都是core
        for j1 in range(len(id_core)):
            if ok_flag:
                break
            j1_id=id_core[j1]
            for j2 in range(j1):
                # 考虑i是否在j1->i->j2最短路中
                if bfs_dist[j2][j1_id]==bfs_dist[j2][i]+bfs_dist[j1][i]:
                    ok_flag=True
                    break
        if ok_flag: # 确实在最短路上
            skeleton_final[r,c]=True
    # export_candidate_mask_tif(nc_path.replace('.nc', '_optm_skeleton.tif'), skeleton_final, water_transform, meta)
    """
        Step 5: BFS得到final_mask
    """
    q = deque()
    for j, (r, c) in enumerate(zip(rows_river, cols_river)):
        if skeleton_final[r,c]:
            q.append((j,1)) # 保留的骨架, 同距离优先
            bfs_mark[r,c]=-1
    for j, (r, c) in enumerate(zip(rows_river, cols_river)):
        if skeleton_mask[r,c] and not skeleton_final[r,c]:
            q.append((j,-1)) # 去掉的骨架
            bfs_mark[r,c]=-1
    final_mask= np.zeros_like(river_mask, dtype=bool)
    final_ids=[]
    while q:
        cur_id,typ = q.popleft()
        r,c=rows_river[cur_id], cols_river[cur_id]
        if typ==1 or prior_river_mask[r,c]:
            final_mask[r,c]=True # 要么保留骨架距离更近, 要么在严格区域内
            final_ids.append(cur_id)
        for dr, dc in dirs8:
            nr, nc = r + dr, c + dc
            if nr < 0 or nc < 0 or nr >= river_mask.shape[0] or nc >= river_mask.shape[1]:
                continue
            if not connect_mask[nr,nc]:
                continue
            if bfs_mark[nr, nc] == -1:
                continue  # 当前BFS已经访问过
            # 更新距离、入队
            idx_next=id_invers[nr,nc]
            bfs_mark[nr, nc] = -1
            q.append((idx_next,typ))
    # print(f"骨架筛除：{final_mask.sum()} / {river_mask.sum()}")
    if np.sum(final_mask)<10:
        return None, None
    
    if save_final_mask:
        curr_dir = os.path.dirname(nc_path)# f'../SWOT_raster_file/Raster_L2_VersionC/combined_tif/basin1
        Basin_index = os.path.basename(curr_dir) # basin1
        root_path = os.path.dirname(os.path.dirname(os.path.dirname(curr_dir))) # f'../SWOT_raster_file
        saved_path = os.path.join(root_path, 'river_mask', Basin_index, str(target_reach_id),
                                    os.path.basename(nc_path).replace('.tif', f'_final_mask_{target_reach_id}.tif'))
        # print(saved_path)
        os.makedirs(os.path.dirname(saved_path), exist_ok=True)
        # export_candidate_mask_tif(saved_path, final_mask, water_transform, meta)
        export_full_size_mask_tif(saved_path, final_mask, water_transform, nc_path)

    final_ids=np.array(final_ids) #最后要的
    rows_river_final=rows_river[final_ids]
    cols_river_final=cols_river[final_ids]
    idxs_final=idxs[final_ids]
    river_vals = np.minimum(data_dict['water_area'][rows_river_final, cols_river_final], 12000)
    xtrk_dist=np.nanmedian(data_dict['cross_track'][rows_river_final, cols_river_final])
    sums_per_vertex = np.bincount(idxs_final, weights=river_vals, minlength=len(points_arr)).astype(float)

    # 转为 python list（最终结果）
    sums_list = sums_per_vertex.tolist()
    # print(sums_list)
    return sums_list,xtrk_dist



def CalculateDistance(point1, point2):
    return geodesic(point1, point2).meters

def ReachPrior(reach, limit_distance=500):
    # reach: series from SWORD
    try:
        geometry = reach.geometry  # 获取第一个河段的几何对象, WSG84
        
        # 计算累计距离
        points = list(geometry.coords)
        points = [(lat, lon) for lon, lat in points]
        cumulative_distances = [0,]
        total_distance = 0
        
        # 计算每个点到前一个点的距离，并累计
        for i in range(1, len(points)):
            dist = CalculateDistance(points[i-1], points[i])
            total_distance += dist
            cumulative_distances.append(total_distance)
        cumulative_distances=np.array(cumulative_distances)*total_distance/cumulative_distances[-1] #有用吗
        rt_list=[]
        for i in range(0, len(cumulative_distances)):
            start_idx=np.where(cumulative_distances>=cumulative_distances[i]-limit_distance)[0][0]
            end_idx=np.where(cumulative_distances<=cumulative_distances[i]+limit_distance)[0][-1]
            dist_straight=CalculateDistance(points[start_idx],points[end_idx])
            dist_path=cumulative_distances[end_idx]-cumulative_distances[start_idx]
            rt_list.append(dist_straight/dist_path)
        # 计算曲率
        # 目标point前后500 m窗口计算
        
        # 将计算结果输出
        results = {
            'distance': cumulative_distances,
            'ratio': rt_list
        }
        return results
    except Exception as e:
        raise ValueError(f"Error in ReachPrior: {e}")



def gaussian_smooth(dist: np.ndarray, w_raw: np.ndarray, window_size: int = 500, sigma: float = 250) -> np.ndarray:
    """
    对 w_raw 序列进行高斯平滑，根据 dist 和给定的窗口大小 (window_size) 和标准差 (sigma)。

    参数:
        dist (np.ndarray): 累计距离序列。
        w_raw (np.ndarray): 对应的原始 w 值。
        window_size (int): 平滑的距离窗口大小 (单位：米)。
        sigma (float): 高斯分布的标准差，用于控制平滑程度。

    返回:
        np.ndarray: 平滑后的 w 值序列。
    """
    # 结果数组
    w_smooth = np.zeros_like(w_raw)

    # 遍历每个 dist 中的元素
    for i in range(3,len(dist)-3):
        # 当前位置的距离和 w 值
        center_distance = dist[i]
        
        # 2. 找到 dist 中在 [dist[i] - window_size, dist[i] + window_size] 范围内的点
        #     即找到 dist[i] 左右 500 米内的点
        idx_left=np.where(dist >= center_distance - window_size)[0][0]
        idx_right=np.where(dist <= center_distance + window_size)[0][-1]
        # mask = (dist >= center_distance - window_size) & (dist <= center_distance + window_size)
        
        # 提取这些点的对应值和距离
        dist_within_window = dist[idx_left:idx_right+1]
        w_within_window = w_raw[idx_left:idx_right+1]

        # 3. 计算高斯权重，均值是 center_distance，标准差是 sigma
        gauss_weights = norm.pdf(dist_within_window, loc=center_distance, scale=sigma)
        
        # 4. 归一化权重
        gauss_weights /= gauss_weights.sum()
        
        # 5. 根据权重加权平均 w_raw 值
        w_smooth[i] = np.sum(gauss_weights * w_within_window)

    return w_smooth
def GetReachCurve(nc_list,reach_series,river_link_series,river_bound_series,target_reach_id:int):
    '''
    nc_list: a list including all raster paths needed to be processed, actually tif files
    reach_series: series from SWORD
    river_link_series: SWORD link shapefile, gpd.GeoDataFrame
    river_bound_series: SWORD bound shapefile, gpd.GeoDataFrame
    target_reach_id: target reach id
    '''
    prior_info=ReachPrior(reach_series)
    dist=np.array(prior_info['distance'])
    nR=len(dist) # number of points along reach
    # nc_base = Path(nc_list).resolve()  # 转换为绝对路径
    filenames=[] # filename list
    curves=[]
    xtrks=[]
    for nc_file in nc_list:
        # cur_nc_path = str(nc_file)
        w_raw,xtrk_dist=GetWidthCurve(nc_file,reach_series,river_link_series,river_bound_series,target_reach_id) #单个文件处理
        if w_raw is None:
            continue
        
        # print(f"【{target_reach_id}】Processing {nc_file}")
        w_raw=np.array(w_raw)
        w_raw[:3]=0 # 去掉头尾3个,??
        w_raw[-3:]=0
        for i in range(3,len(w_raw)-3):
            w_raw[i]/=0.5*(dist[i+1]-dist[i-1]) # 面积->宽度
        w_smoothed=gaussian_smooth(dist,w_raw,500,250) # 推荐去除头尾5/10个
        filenames.append(Path(nc_file).stem)
        curves.append(w_smoothed)
        xtrks.append(xtrk_dist)
        
    prior_info['distance']=dist
    prior_info['filename']=filenames
    prior_info['width_curve']=curves
    prior_info['xtrk']=xtrks
    # print(curves)
    return prior_info