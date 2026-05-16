from raster_prep import GetReachCurve
from auxi import Filename2Numbers, Filename2Datetime, Dist2Q
from width_smoother import HampelFilter, GetSmoother
import os
import pickle
import numpy as np
import geopandas as gpd
from collections import defaultdict
import logging

def CalculateWidth(nc_base,original_shp,link_shp,bound_shp,
        target_reach_id:int,curve_path:str,debug_mode=False):
    """
    nc_base: a list including all raster paths needed to be processed
    original_shp: current SWORD reach's series, gpd.GeoSeries
    link_shp: 严格边界，gpd.GeoDataFrame
    bound_shp: 宽松(裁剪)边界，gpd.GeoDataFrame
    返回按时间排序的信息, 且在栅格文件夹记录了每一个mask
    """
    # Step 1: 获得栅格的优化掩膜
    if os.path.exists(curve_path):
        with open(curve_path, 'rb') as f:
            results = pickle.load(f)
    else:
        results=GetReachCurve(nc_base,original_shp,link_shp,bound_shp,target_reach_id) #沿程河宽曲线
        with open(curve_path, 'wb') as f:
            pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)
    # 看看先验信息
    # target_gdf = gpd.read_file(original_shp)
    # target_shapes = original_shp[original_shp['reach_id'] == target_reach_id]
    # target_shape = target_shapes.iloc[0]
    width_p = original_shp['width']
    length_p = original_shp['reach_len']
    if debug_mode:
        print(f"width: {width_p},length: {length_p}")
    # Step 2: 按照 pass处理，因为有的track有系统性偏差，或者在一些地方没有值
    pass_dict=defaultdict(list)
    width_limit=max(20,0.2*width_p) # 最小宽度
    zero_pos=defaultdict(list)
    for filename, curve in zip(results['filename'], results['width_curve']):
        if np.nanmax(curve)<width_limit:
            continue
        _,pas = Filename2Numbers(filename) # cycle, pass
        curve = np.array(curve)
        curve = np.where(curve<10, 0, curve)

        pass_dict[pas].append(curve)
        none_pos=np.where(curve<1)[0] # 宽度<1的index array
        if len(none_pos)>0.1*len(curve):
            # 说明栅格没有完全覆盖河段，未覆盖区域比较多了
            half_len=len(curve)//2
            left_more=2*np.sum(none_pos<half_len)-len(none_pos)
            # >0说明左边0多，<0说明右边，=0说明一样多
            if left_more>0:
                zero_p=none_pos[-1]
            else:
                zero_p=none_pos[0]
            zero_pos[pas].append(zero_p)
    if debug_mode:
        for pas,widths in pass_dict.items():
            print(pas,np.median(widths))
    track_median={}
    track_nstd={}
    # track=pass
    # 这里计算的是, 每一个轨道的若干观测, 他们在空间尺度聚合后的结果, 因此结果是空间尺度的曲线
    for pas_id, curves in sorted(pass_dict.items()):
        curves_array = np.array(curves) # shape: (n_curves, curve_length)
        median_curve = np.median(curves_array, axis=0) # 沿着曲线的每个点计算中值
        nstd_curve = np.std(curves_array, axis=0)/(median_curve+1)   # 归一化的标准差或许更好
        nstd_curve[nstd_curve>3]=3 # 误差达到3倍, 其实已经没有意义了, 这里方便画图好看
        track_median[pas_id]=median_curve
        track_nstd[pas_id]=nstd_curve
    # 上述都是选取同一个pass，把所有cycle的观测进行聚合
    # Step 3: 计划选取长度为3 km的子河段, 枚举每个选择, 综合考虑多个指标
    window_length = 1500  # 3 km
    dist=np.array(results['distance'])
    pass_ids = list(track_median.keys())
    consistency = np.zeros_like(dist) # 表示不同轨道的中值曲线空间变化趋势是否一致, 越高越好
    max_nstd=np.zeros_like(dist) # 表示是否存在巨大离群值, 太大不好
    mean_wind=np.zeros_like(dist) # 平均弯曲程度, 理想为1
    windingness=np.array(results['ratio']) # 计算方式是一个窗口范围内的直线距离/河道距离, 越大越好
    for i in range(len(dist)):
        start =np.where(dist>=dist[i]-window_length)[0][0]
        end = np.where(dist<=dist[i]+window_length)[0][-1]
        mean_wind[i]=np.nanmean(windingness[start:end+1])

        window_median = np.array([track_median[pass_id][start:end+1] for pass_id in pass_ids])
        window_nstd=np.array([track_nstd[pass_id][start:end+1] for pass_id in pass_ids])
        if window_median.size == 0: #说明这个reach没有任何观测
            widths={}
            widths['width'] = []
            widths['time'] = []
            widths['cycle'] = []
            widths['pass'] = []
            widths['width_r'] = []
            widths['width_r_u'] = []
            return widths

        max_nstd[i]=np.nanmax(window_nstd)
        
        if window_median.shape[0] > 1:#多个track
            correlation_matrix = np.corrcoef(window_median)
            consistency[i] = np.mean(correlation_matrix[np.triu_indices_from(correlation_matrix, 1)])
            if np.isnan(consistency[i]): #这说明有一个track全是0, 通常是因为一个track全0, 相当于用不了
                consistency[i] = np.nanmean(correlation_matrix[np.triu_indices_from(correlation_matrix, 1)])*0.8
                if np.isnan(consistency[i]):
                    consistency[i]=0.4
        else:
            consistency[i] = 1
        if consistency[i]<=0:
            continue # 这也太差了
        for j in range(len(window_median)):
            if np.nanmin(window_median[j])<width_limit:
                #窗口有track的观测中值<宽度下限，设置惩罚
                consistency[i]*=0.5 # 最好所有track都有值
    # 定量计算分数, 选最好的
    nstd_limit=max(0.5,np.quantile(max_nstd,0.2)) # 不能太大
    rest_cc=consistency[max_nstd<=nstd_limit] # 防止最后一个不剩
    cc_limit=min(0.5,np.quantile(rest_cc, 0.8)) # 不能太小
    score=0.5*mean_wind**2+0.3*consistency-0.2*max_nstd # 选score最大的
    bad_mask=(max_nstd>nstd_limit)|(consistency<cc_limit)|(dist<window_length)|(dist>dist[-1]-window_length) #不考虑
    for pass_id in zero_pos.keys():#pass
        pos=int(np.nanmedian(zero_pos[pass_id]))
        # print('? ',pass_id,pos,dist[pos])
        # 在点pos断开
        infl_mask=np.abs(dist-dist[pos])<window_length # 太近就受到影响
        infl_val=np.exp(-2 * ((dist-dist[pos]) / window_length)**2) # 最多扣1，最少扣18%，高斯
        score[infl_mask]-=infl_val[infl_mask]# 绝对扣分？
    score[bad_mask]=-1e5
    optm_idx=np.argmax(score)
    optm_start=np.where(dist>=dist[optm_idx]-window_length)[0][0]
    optm_end=np.where(dist<=dist[optm_idx]+window_length)[0][-1]
    if debug_mode:
        print(optm_idx,dist[optm_idx])
        print(f"Range: {dist[optm_start]}-{dist[optm_end]}")
    widths={}
    widths['id_start']=optm_start
    widths['id_end']=optm_end #index
    # 按时间排序的值
    cycle_list=[]
    pass_list=[]
    time_list=[]
    width_list=[]
    width_u_list=[]
    xtrk_list=[]
    for filename, curve, xtrk in zip(results['filename'], results['width_curve'], results['xtrk']):
        if np.max(curve)<width_limit:
            continue
        sub_curve=np.array(curve)[optm_start:optm_end+1]
        w=np.nanmean(sub_curve)
        if w<width_limit:
            continue
        cycle,pas = Filename2Numbers(filename)
        time_list.append(Filename2Datetime(filename)) #datetime
        cycle_list.append(cycle)
        pass_list.append(pas)
        width_list.append(w)
        width_u_list.append(np.nanstd(sub_curve))
        xtrk_list.append(xtrk)
    
    if len(width_list) == 0: #没有合适的观测值
        widths['width'] = []
        widths['time'] = []
        widths['cycle'] = []
        widths['pass'] = []
        widths['width_r'] = []
        widths['width_r_u'] = []
        return widths

    time_list=np.array(time_list)
    time_idx=np.argsort(time_list) #ascending order
    time_list=time_list[time_idx]
    cycle_list=np.array(cycle_list)[time_idx]
    pass_list=np.array(pass_list)[time_idx]
    width_list=np.array(width_list)[time_idx]
    width_u_list=np.array(width_u_list)[time_idx]
    xtrk_list=np.array(xtrk_list)[time_idx]
    multi_mask=np.zeros_like(time_list,dtype=bool)
    # 去掉相同时刻的结果
    for i in range(1,len(multi_mask)):
        if (time_list[i]-time_list[i-1]).seconds<3600:
            multi_mask[i-1]=True
    cycle_list=cycle_list[~multi_mask]
    pass_list=pass_list[~multi_mask]
    time_list=time_list[~multi_mask]
    width_list=width_list[~multi_mask]
    width_u_list=width_u_list[~multi_mask]
    xtrk_list=xtrk_list[~multi_mask]
    widths['width_r']=width_list # widths without smoothing
    widths['width_r_u']=width_u_list
    ### 以下为后处理
    # # Post 1: 加入track筛选
    # w1=np.zeros_like(width_list)
    # unique_pass=np.unique(pass_list)
    # w_in_pass=[]
    # q_in_pass=[]
    # for pas in unique_pass:
    #     pass_mask=(pass_list == pas)
    #     w=np.median(width_list[pass_mask])
    #     xtrks=np.median(xtrk_list[pass_mask])
    #     w_in_pass.append(w)
    #     q_in_pass.append(Dist2Q(xtrks))
    # w_in_pass=np.array(w_in_pass)
    # q_in_pass=np.array(q_in_pass)
    # width_avg=np.sum(w_in_pass*q_in_pass)/np.sum(q_in_pass)
    # if debug_mode:
    #     print(width_avg)
    # # 最后将中值校准到这个值
    # for pas,w in zip(unique_pass,w_in_pass):
    #     pass_mask=(pass_list == pas)
    #     cali_rate=width_avg/w
    #     w1[pass_mask]=width_list[pass_mask]*cali_rate
    #     if debug_mode:
    #         print(f"{pas}: mutiply {cali_rate}")
    #     # 不确定度已经算不来了
    # # Post 2: Hampel去除异常值
    w1=width_list.copy()
    w2=HampelFilter(w1)
    # Post 3: 数据平滑，默认使用高斯平滑
    times=time_list-time_list[0]
    times=np.array([ti.total_seconds()/86400 for ti in times]) # 天数
    w3=GetSmoother('gaussian',h=10).smooth(times,w2)
    widths['cycle']=cycle_list
    widths['pass']=pass_list
    widths['time']=time_list
    widths['width']=w3
    return widths
def GetReachWidth(nc_base,original_shp,link_shp,bound_shp,target_reach_id,
                curve_folder,data_folder,debug_mode=False):
    curve_file=os.path.join(curve_folder,f"reach_{target_reach_id}.pkl") # curve along reach for different measurements
    data_file=os.path.join(data_folder,f"reach_{target_reach_id}.pkl") # final width time series
    if os.path.exists(data_file):
        with open(data_file, 'rb') as f:
            widths = pickle.load(f)
    else:
        widths=CalculateWidth(nc_base,original_shp,link_shp,bound_shp,target_reach_id,
            curve_file,debug_mode)
        with open(data_file, 'wb') as f:
            pickle.dump(widths, f, protocol=pickle.HIGHEST_PROTOCOL)
    return widths