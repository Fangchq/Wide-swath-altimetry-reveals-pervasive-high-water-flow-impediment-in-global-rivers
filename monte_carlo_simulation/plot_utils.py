import os
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
import cartopy.feature as cfeature
from matplotlib.ticker import MultipleLocator
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.colors import ListedColormap, BoundaryNorm
from math import sqrt, ceil
import datetime
from scipy.stats import gaussian_kde, linregress
import statsmodels.api as sm
import json
import numbers
import random
import string

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['pdf.fonttype'] = 42      # 输出TrueType字体而不是Type 3字体
plt.rcParams['ps.fonttype'] = 42       # PostScript输出也使用TrueType字体


def plot_reach_slope_normal_withbar(plot_gdf, plot_column, vmin, vmax, cmap, ax, title_name, 
                                    reaches_gdf, scale_interval, lw=1.5):
    '''
    reaches_gdf : all reaches in the study area
    plot_gdf : reaches to be plotted
    plot_column : column to be plotted
    vmin, vmax : minimum and maximum values of the plot_column
    cmap : color map
    ax : axes
    title_name : title of the plot
    scale_interval : interval of the color bar
    lw : line width
    '''
    #cmap = 'RdBu'  # 更好的颜色映射
    #vmin, vmax = -3, 3 #plot_gdf['reach_median_slope'].min(), plot_gdf['reach_median_slope'].max()
    lon_min, lon_max = plot_gdf['reach_lon'].min(), plot_gdf['reach_lon'].max()
    lat_min, lat_max = plot_gdf['reach_lat'].min(), plot_gdf['reach_lat'].max()

    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE)
    ax.add_feature(cfeature.BORDERS, linestyle=':',alpha=0.5)
    ax.add_feature(cfeature.LAND, color='gainsboro', alpha=0.1)
    #ax.add_feature(cfeature.LAND, color='darkgray', alpha=0.7)
    ax.add_feature(cfeature.OCEAN, color='lightcyan', alpha=0.3)
    ax.add_feature(cfeature.LAKES, color='skyblue', alpha=0.5)

    #china_polygon.plot(ax=ax, linewidth=1, color='none')
    reaches_gdf.plot(ax=ax, color='gray', alpha=0.3, linewidth=0.5, transform=ccrs.PlateCarree(), linestyle='-')
    line_plot = plot_gdf.plot(
        ax=ax, 
        column=plot_column, 
        cmap=cmap,
        vmin=vmin,
        vmax=vmax, 
        alpha=0.7,
        linewidth=lw,
        transform=ccrs.PlateCarree(),
        zorder=5
    )

    gl=ax.gridlines(crs=ccrs.PlateCarree(),
                    draw_labels=True,
                    linewidth=0.5,
                    color='gray',
                    alpha=0.5,
                    linestyle='--',
                    xlocs=np.arange(-180,181,10),
                    ylocs=np.arange(-90,91,10),
    )
    # 设置标签格式
    gl.xlabel_style = {'size': 14, 'color': 'black'}
    gl.ylabel_style = {'size': 14, 'color': 'black'}
    gl.xformatter = LongitudeFormatter(zero_direction_label=False, number_format='.0f')
    gl.yformatter = LatitudeFormatter(number_format='.0f')

    gl.top_labels = True
    gl.right_labels = False
    gl.bottom_labels = False
    gl.left_labels = True

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=Normalize(vmin=vmin, vmax=vmax))
    sm._A = []
    cbar0 = plt.colorbar(sm, ax=ax, orientation='horizontal', fraction=0.05, pad=0.02, ticks = [vmin, 0, vmax])
    cbar0.ax.tick_params(labelsize=16)
    cbar0.ax.xaxis.set_major_locator(MultipleLocator(scale_interval))
    cbar0.set_label(title_name,fontsize=18)
    return cbar0

def plot_reach_slope_normal_withbar_discrete(plot_gdf, plot_column, cmap, boundaries, ax, 
                                            title_name, reaches_gdf, lw=1.5):
    # with the middle range displayed in white and the other ranges displayed in red and blue
    lon_min, lon_max = plot_gdf['reach_lon'].min(), plot_gdf['reach_lon'].max()
    lat_min, lat_max = plot_gdf['reach_lat'].min(), plot_gdf['reach_lat'].max()

    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE)
    ax.add_feature(cfeature.BORDERS, linestyle=':', alpha=0.5)
    ax.add_feature(cfeature.LAND, color='gainsboro', alpha=0.1)
    ax.add_feature(cfeature.OCEAN, color='lightcyan', alpha=0.3)
    ax.add_feature(cfeature.LAKES, color='skyblue', alpha=0.5)

    # Create custom colormap with 7 discrete colors
    rdbu = plt.cm.get_cmap(cmap)

    if len(boundaries) % 2 != 0:
        raise ValueError("Number of boundaries must be even.")
    
    n_reds = len(boundaries) // 2 - 1
    n_blues = len(boundaries) // 2 - 1
    reds = rdbu(np.linspace(0.05, 0.35, n_reds))
    white = np.array([[1, 1, 1, 1]])
    blues = rdbu(np.linspace(0.65, 0.95, n_blues))
    
    # Combine colors
    colors = np.vstack((reds, white, blues))
    custom_cmap = ListedColormap(colors, name=cmap)
    norm = BoundaryNorm(boundaries, custom_cmap.N)

    reaches_gdf.plot(ax=ax, color='gray', alpha=0.3, linewidth=0.5, 
                    transform=ccrs.PlateCarree(), linestyle='-', zorder=1)
    line_plot = plot_gdf.plot(
        ax=ax, 
        column=plot_column, 
        cmap=custom_cmap,
        norm=norm, 
        alpha=1,
        linewidth=lw,
        transform=ccrs.PlateCarree(),
        zorder=5
    )
    gl = ax.gridlines(crs=ccrs.PlateCarree(),
                    draw_labels=True,
                    linewidth=0.5,
                    color='gray',
                    alpha=0.5,
                    linestyle='--',
                    xlocs=np.arange(-180, 181, 10),
                    ylocs=np.arange(-90, 91, 10),
    )
    
    gl.xlabel_style = {'size': 14, 'color': 'black'}
    gl.ylabel_style = {'size': 14, 'color': 'black'}
    gl.xformatter = LongitudeFormatter(zero_direction_label=False, number_format='.0f')
    gl.yformatter = LatitudeFormatter(number_format='.0f')

    gl.top_labels = True
    gl.right_labels = False
    gl.bottom_labels = False
    gl.left_labels = True

    sm = plt.cm.ScalarMappable(cmap=custom_cmap, norm=norm)
    sm._A = []
    cbar0 = plt.colorbar(sm, ax=ax, orientation='horizontal', fraction=0.05, pad=0.02, ticks = boundaries)
    cbar0.ax.tick_params(labelsize=16)
    cbar0.set_label(title_name, fontsize=18)
    
    return cbar0

def plot_point_slope_normal_withbar(plot_gdf, plot_column, vmin, vmax, cmap, ax, title_name, 
                                    reaches_gdf, scale_interval, pointsize = 5):
    '''
    reaches_gdf : all reaches in the study area
    plot_gdf : nodes to be plotted
    plot_column : column to be plotted
    vmin, vmax : minimum and maximum values of the plot_column
    cmap : color map
    ax : axes
    title_name : title of the plot
    scale_interval : interval of the color bar
    pointsize : size of the points
    '''
    lon_min, lon_max = plot_gdf['reach_lon'].min(), plot_gdf['reach_lon'].max()
    lat_min, lat_max = plot_gdf['reach_lat'].min(), plot_gdf['reach_lat'].max()

    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE)
    ax.add_feature(cfeature.BORDERS, linestyle=':',alpha=0.5)
    ax.add_feature(cfeature.LAND, color='gainsboro', alpha=0.1)
    #ax.add_feature(cfeature.LAND, color='darkgray', alpha=0.7)
    ax.add_feature(cfeature.OCEAN, color='lightcyan', alpha=0.3)
    ax.add_feature(cfeature.LAKES, color='skyblue', alpha=0.5)

    reaches_gdf.plot(ax=ax, color='gray', alpha=0.3, linewidth=0.5, transform=ccrs.PlateCarree(), linestyle='-')
    ax.scatter(
        plot_gdf['reach_lon'],
        plot_gdf['reach_lat'],
        s=pointsize,
        c=plot_gdf[plot_column],
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
        zorder = 5
    )
    gl=ax.gridlines(crs=ccrs.PlateCarree(),
                    draw_labels=True,
                    linewidth=0.5,
                    color='gray',
                    alpha=0.5,
                    linestyle='--',
                    xlocs=np.arange(-180,181,10),
                    ylocs=np.arange(-90,91,10),
    )
    # 设置标签格式
    gl.xlabel_style = {'size': 14, 'color': 'black'}
    gl.ylabel_style = {'size': 14, 'color': 'black'}
    gl.xformatter = LongitudeFormatter(zero_direction_label=False, number_format='.0f')
    gl.yformatter = LatitudeFormatter(number_format='.0f')

    gl.top_labels = True
    gl.right_labels = False
    gl.bottom_labels = False
    gl.left_labels = True

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=Normalize(vmin=vmin, vmax=vmax))
    sm._A = []
    cbar0 = plt.colorbar(sm, ax=ax, orientation='horizontal', fraction=0.05, pad=0.02, ticks = [vmin, 0, vmax])
    cbar0.ax.tick_params(labelsize=16)
    cbar0.ax.xaxis.set_major_locator(MultipleLocator(scale_interval))
    cbar0.set_label(title_name,fontsize=18)
    return cbar0


def plot_point_slope_normal_withbar_discrete(plot_gdf, plot_column, cmap, boundaries, ax, 
                                            title_name, reaches_gdf, pointsize=5):
    '''
    reaches_gdf : all reaches in the study area
    plot_gdf : nodes to be plotted
    plot_column : column to be plotted
    cmap : color map
    boundaries : boundaries of the color bar
    ax : axes
    title_name : title of the plot
    pointsize : size of the points
    '''
    lon_min, lon_max = plot_gdf['reach_lon'].min(), plot_gdf['reach_lon'].max()
    lat_min, lat_max = plot_gdf['reach_lat'].min(), plot_gdf['reach_lat'].max()

    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE)
    ax.add_feature(cfeature.BORDERS, linestyle=':', alpha=0.5)
    ax.add_feature(cfeature.LAND, color='gainsboro', alpha=0.1)
    ax.add_feature(cfeature.OCEAN, color='lightcyan', alpha=0.3)
    ax.add_feature(cfeature.LAKES, color='skyblue', alpha=0.5)

    # Create custom colormap with 7 discrete colors
    rdbu = plt.cm.get_cmap(cmap)
    if len(boundaries) % 2 != 0:
        raise ValueError("Number of boundaries must be even.")
    
    n_reds = len(boundaries) // 2 - 1
    n_blues = len(boundaries) // 2 - 1
    reds = rdbu(np.linspace(0.05, 0.35, n_reds))
    white = np.array([[1, 1, 1, 1]])
    blues = rdbu(np.linspace(0.65, 0.95, n_blues))
    
    # Combine colors
    colors = np.vstack((reds, white, blues))
    custom_cmap = ListedColormap(colors, name=cmap)
    norm = BoundaryNorm(boundaries, custom_cmap.N)

    reaches_gdf.plot(ax=ax, color='gray', alpha=0.3, linewidth=0.5, 
                    transform=ccrs.PlateCarree(), linestyle='-', zorder=1)
    
    scatter = ax.scatter(
        plot_gdf['reach_lon'],
        plot_gdf['reach_lat'],
        s=pointsize,
        c=plot_gdf[plot_column],
        cmap=custom_cmap,
        norm=norm,
        zorder=5
    )
    
    gl = ax.gridlines(crs=ccrs.PlateCarree(),
                    draw_labels=True,
                    linewidth=0.5,
                    color='gray',
                    alpha=0.5,
                    linestyle='--',
                    xlocs=np.arange(-180, 181, 10),
                    ylocs=np.arange(-90, 91, 10),
    )
    
    gl.xlabel_style = {'size': 14, 'color': 'black'}
    gl.ylabel_style = {'size': 14, 'color': 'black'}
    gl.xformatter = LongitudeFormatter(zero_direction_label=False, number_format='.0f')
    gl.yformatter = LatitudeFormatter(number_format='.0f')

    gl.top_labels = True
    gl.right_labels = False
    gl.bottom_labels = False
    gl.left_labels = True

    cbar0 = plt.colorbar(scatter, ax=ax, orientation='horizontal', 
                         fraction=0.05, pad=0.02, 
                         ticks=boundaries)
    cbar0.ax.tick_params(labelsize=16)
    cbar0.set_label(title_name, fontsize=18)
    
    return cbar0


def plot_reach_slope_custom_withoutbar(plot_gdf, plot_column, vmin, vmax, mid_value_white, ax, 
                                        title_name, reaches_gdf, lw=1.5):
                                        
    lon_min, lon_max = plot_gdf['reach_lon'].min(), plot_gdf['reach_lon'].max()
    lat_min, lat_max = plot_gdf['reach_lat'].min(), plot_gdf['reach_lat'].max()

    #cmap = 'RdBu'  # 更好的颜色映射
    #vmin, vmax = -3, 3 #plot_gdf['reach_median_slope'].min(), plot_gdf['reach_median_slope'].max()
    lin_norm = Normalize(vmin=vmin, vmax=vmax)
    frac = (mid_value_white-vmin) / (vmax - vmin)
    ε = 0.0001 / (vmax - vmin)
    interpolate_n = min(100000, int(1/(2*ε)))
    #print(ε)
    
    cdict = [
        (0.0, 'red'),
        (frac-ε, "#fdd1bd99"),
        (frac+ε, "#c5e4f3a7"),
        (1.0, 'blue')
    ]
    '''
    cdict = [
        (0.00, '#67001f'),
        (max(0.00, frac-ε), '#f4a582'),
        (min(1.00, frac+ε), '#92c5de'),
        (1.00, '#2166ac'),
    ]
    '''
    mid_camp = LinearSegmentedColormap.from_list('CustomRdBu', cdict, N=interpolate_n)

    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE)
    ax.add_feature(cfeature.BORDERS, linestyle=':',alpha=0.5)
    ax.add_feature(cfeature.LAND, color='gainsboro', alpha=0.1)
    #ax.add_feature(cfeature.LAND, color='darkgray', alpha=0.7)
    ax.add_feature(cfeature.OCEAN, color='lightcyan', alpha=0.3)
    ax.add_feature(cfeature.LAKES, color='skyblue', alpha=0.5)

    #china_polygon.plot(ax=ax, linewidth=1, color='none')
    reaches_gdf.plot(ax=ax, color='gray', alpha=0.3, linewidth=0.5, transform=ccrs.PlateCarree(), linestyle='-')
    line_plot = plot_gdf.plot(
        ax=ax, 
        column=plot_column, 
        cmap=mid_camp, 
        norm=lin_norm, 
        alpha=1,
        linewidth=lw,
        transform=ccrs.PlateCarree(),
        zorder=5
    )

    gl=ax.gridlines(crs=ccrs.PlateCarree(),
                    draw_labels=True,
                    linewidth=0.5,
                    color='gray',
                    alpha=1,
                    linestyle='--',
                    xlocs=np.arange(-180,181,10),
                    ylocs=np.arange(-90,91,10),
    )
    # 设置标签格式
    gl.xlabel_style = {'size': 14, 'color': 'black'}
    gl.ylabel_style = {'size': 14, 'color': 'black'}
    gl.xformatter = LongitudeFormatter(zero_direction_label=False, number_format='.0f')
    gl.yformatter = LatitudeFormatter(number_format='.0f')

    gl.top_labels = True
    gl.right_labels = False
    gl.bottom_labels = False
    gl.left_labels = True

    ax.set_title(title_name, fontsize=16)
    return mid_camp, lin_norm

def plot_reach_slope_custom_withbar(plot_gdf, plot_column, vmin, vmax, mid_value_white, ax, title_name, 
                                    reaches_gdf, scale_interval, lw=1.5):
    '''
    reaches_gdf : all reaches in the study area
    plot_gdf : reaches to be plotted
    plot_column : column to be plotted
    vmin, vmax : minimum and maximum values of the plot_column
    mid_value_white : middle value of the color bar
    ax : axes
    title_name : title of the plot
    scale_interval : interval of the color bar
    lw : line width
    '''
    lon_min, lon_max = plot_gdf['reach_lon'].min(), plot_gdf['reach_lon'].max()
    lat_min, lat_max = plot_gdf['reach_lat'].min(), plot_gdf['reach_lat'].max()

    #cmap = 'RdBu'  # 更好的颜色映射
    #vmin, vmax = -3, 3 #plot_gdf['reach_median_slope'].min(), plot_gdf['reach_median_slope'].max()
    lin_norm = Normalize(vmin=vmin, vmax=vmax)
    frac = (mid_value_white-vmin) / (vmax - vmin)
    ε = 0.0001 / (vmax - vmin)
    interpolate_n = min(100000, int(1/(2*ε)))
  
    cdict = [
        (0.0, 'red'),
        (frac-ε, "#fdd1bd99"),
        (frac+ε, "#c5e4f3a7"),
        (1.0, 'blue')
    ]
    '''
    cdict = [
        (0.00, '#67001f'),
        (max(0.00, frac-ε), '#f4a582'),
        (min(1.00, frac+ε), '#92c5de'),
        (1.00, '#2166ac'),
    ]
      '''
    mid_camp = LinearSegmentedColormap.from_list('CustomRdBu', cdict, N=interpolate_n)

    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE)
    ax.add_feature(cfeature.BORDERS, linestyle=':',alpha=0.5)
    ax.add_feature(cfeature.LAND, color='gainsboro', alpha=0.1)
    #ax.add_feature(cfeature.LAND, color='darkgray', alpha=0.7)
    ax.add_feature(cfeature.OCEAN, color='lightcyan', alpha=0.3)
    ax.add_feature(cfeature.LAKES, color='skyblue', alpha=0.5)

    #china_polygon.plot(ax=ax, linewidth=1, color='none')
    reaches_gdf.plot(ax=ax, color='gray', alpha=0.3, linewidth=0.5, transform=ccrs.PlateCarree(), linestyle='-')
    line_plot = plot_gdf.plot(
        ax=ax, 
        column=plot_column, 
        cmap=mid_camp, 
        norm=lin_norm, 
        alpha=1,
        linewidth=lw,
        transform=ccrs.PlateCarree(),
        zorder=5
    )

    gl=ax.gridlines(crs=ccrs.PlateCarree(),
                    draw_labels=True,
                    linewidth=0.5,
                    color='gray',
                    alpha=1,
                    linestyle='--',
                    xlocs=np.arange(-180,181,10),
                    ylocs=np.arange(-90,91,10),
    )
    # 设置标签格式
    gl.xlabel_style = {'size': 14, 'color': 'black'}
    gl.ylabel_style = {'size': 14, 'color': 'black'}
    gl.xformatter = LongitudeFormatter(zero_direction_label=False, number_format='.0f')
    gl.yformatter = LatitudeFormatter(number_format='.0f')

    gl.top_labels = True
    gl.right_labels = False
    gl.bottom_labels = False
    gl.left_labels = True

    sm = plt.cm.ScalarMappable(cmap=mid_camp, norm=lin_norm)
    sm._A = []
    cbar0 = plt.colorbar(sm, ax=ax, orientation='horizontal', fraction=0.05, pad=0.02, ticks = [vmin, 0, vmax])
    cbar0.ax.tick_params(labelsize=16)
    cbar0.ax.xaxis.set_major_locator(MultipleLocator(scale_interval))
    cbar0.set_label(title_name,fontsize=18)

    return cbar0

def plot_WSE_WSS_time_series(plot_gdf, vis_reaches, suffix, figsize,
                             confluence_idx=None, legend_display=True, return_fig=True):
    '''
    plot_gdf : reach dataframe, gdf
    vis_reaches : reaches to be plotted, list of reach_ids
    suffix : suffix of the plot_column, point or dire, ice or not?
    figsize: tuple
    confluence_idx : the index of the confluence reach (the reach downstream the confluence point), 0-based
    #貌似point更好！！！point是基于点坡度得到月尺度坡度；dire则跳过点坡度，直接计算河段坡度
    Example of vis_reaches:
    #vis_reaches = [43430900081, 43430900091, 43430900111, 43450100011, 43450100021, 43450100031, 43450100041, 43450100051, 43450100061] #长江(鄱阳湖)主干道
    #vis_reaches = [43450100071, 43450200011, 43450200023, 43450200031, 43450200043] #长江-湖泊
    #vis_reaches = [43450900031, 43450900051] #长江武汉主干道
    vis_reaches = [43470000211, 43481000011, 43481000023, 43481000163,43481000273] #长江-洞庭湖
    #vis_reaches = [43470000181, 43470000191, 43470000201, 43470000211, 43491100021, 43491100031,43491100041, 43491100051, 43491100061] #长江(洞庭湖)主干道
    #vis_reaches = [45293000101, 45295000011, 45295000021, 45295000031, 45295000041] #林芝雅鲁藏布江段
    #vis_reaches = [42230000021, 42230000221, 42221000011, 42221000021, 42221000031, 42221000041, 42221000051] #松花江北端
    '''
    n_figs = len(vis_reaches)
    nrows = int(sqrt(n_figs))
    ncols = ceil(n_figs/nrows)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = axes.flatten()

    fig_count, total_count = 0, 0
    months = np.arange(1, 13, 1)

    while total_count<n_figs:
        ax = axes[fig_count]
        try:
            month_wse_values = plot_gdf.loc[plot_gdf['reach_id'] == vis_reaches[total_count], 'reach_month_wse'+suffix].values[0]
            month_slope_values = plot_gdf.loc[plot_gdf['reach_id'] == vis_reaches[total_count], 'reach_month_slope'+suffix].values[0]
            month_wse_values = np.array(month_wse_values)
            month_slope_values = np.array(month_slope_values)
            corr = plot_gdf.loc[plot_gdf['reach_id'] == vis_reaches[total_count], 'wse-slope-corr'+suffix].values[0]
            pvalue = plot_gdf.loc[plot_gdf['reach_id'] == vis_reaches[total_count], 'wse-slope-p'+suffix].values[0]
            S0 = plot_gdf.loc[plot_gdf['reach_id'] == vis_reaches[total_count], 'Slope_0'+suffix].values[0]
            total_count+=1
        except:
            total_count+=1
            continue
        # only show reaches with at least 6 months of valid WSS and WSE
        if pd.Series(month_wse_values-month_slope_values).count() >= 6:
            ax.plot(months, month_wse_values, label='WSE', color='blue', marker='o', markersize=5, linewidth=1.5)
            ax.tick_params(axis='y', labelcolor='blue')
            ax.tick_params(labelsize=12)

            if confluence_idx is not None:
                if total_count-1 <= confluence_idx:
                    ax.set_title(f'{vis_reaches[total_count-1]} downstream of confluence', fontsize=14)
                else:
                    ax.set_title(f'{vis_reaches[total_count-1]} upstream of confluence', fontsize=14)
            else:
                ax.set_title(vis_reaches[total_count-1], fontsize=14)

            ax_right = ax.twinx()
            ax_right.plot(months, month_slope_values, label='Slope', color='red', marker='o', markersize=5, linewidth=1.5)
            ax_right.tick_params(axis='y', labelcolor='red')
            ax_right.tick_params(labelsize=12)

            text =f'Corr = {corr:.2f}\n p = {pvalue:.2f}\n S0 = {S0:.2f}' #cm/km
            ax.text(0.05, 0.85, text, transform=ax_right.transAxes, fontsize=14,
                        verticalalignment='top', zorder = 5, color='k')
            ax.set_xlim([0.5, 12.5])
            
            fig_count += 1

    for j in range(fig_count, nrows * ncols):
        axes[j].set_visible(False)

    if legend_display:
        axes[fig_count-1].legend(loc='upper left', fontsize=14)

    plt.subplots_adjust(hspace=0.5, wspace=0.5)
    plt.show()

    if return_fig:
        return fig
    
def plot_WSE_width_time_series(plot_gdf, vis_reaches, suffix, figsize,
                             confluence_idx=None, legend_display=True, return_fig=True):
    '''
    plot_gdf : reach dataframe, gdf
    vis_reaches : reaches to be plotted, list of reach_ids
    suffix : suffix of the plot_column, ice or not?
    figsize: tuple
    confluence_idx : the index of the confluence reach (the reach downstream the confluence point), 0-based
    '''
    n_figs = len(vis_reaches)
    nrows = int(sqrt(n_figs))
    ncols = ceil(n_figs/nrows)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = axes.flatten()

    fig_count, total_count = 0, 0
    months = np.arange(1, 13, 1)

    while total_count<n_figs:
        ax = axes[fig_count]
        try:
            month_wse_values = plot_gdf.loc[plot_gdf['reach_id'] == vis_reaches[total_count], 'reach_month_wse'+suffix].values[0]
            month_width_values = plot_gdf.loc[plot_gdf['reach_id'] == vis_reaches[total_count], 'reach_month_width_dire_noice'].values[0]
            month_wse_values = np.array(month_wse_values)
            month_width_values = np.array(month_width_values)
            corr = plot_gdf.loc[plot_gdf['reach_id'] == vis_reaches[total_count], 'width-wse-corr'+suffix].values[0]
            pvalue = plot_gdf.loc[plot_gdf['reach_id'] == vis_reaches[total_count], 'width-wse-p'+suffix].values[0]
            total_count+=1
        except:
            total_count+=1
            continue
        # only show reaches with at least 6 months of valid widths and WSE
        if pd.Series(month_wse_values-month_width_values).count() >= 6:
            ax.plot(months, month_wse_values, label='WSE', color='blue', marker='o', markersize=5, linewidth=1.5)
            ax.tick_params(axis='y', labelcolor='blue')
            ax.tick_params(labelsize=12)

            if confluence_idx is not None:
                if total_count-1 <= confluence_idx:
                    ax.set_title(f'{vis_reaches[total_count-1]} downstream of confluence', fontsize=14)
                else:
                    ax.set_title(f'{vis_reaches[total_count-1]} upstream of confluence', fontsize=14)
            else:
                ax.set_title(vis_reaches[total_count-1], fontsize=14)

            ax_right = ax.twinx()
            ax_right.plot(months, month_width_values, label='Width', color='green', marker='o', markersize=5, linewidth=1.5)
            ax_right.tick_params(axis='y', labelcolor='green')
            ax_right.tick_params(labelsize=12)

            text =f'Corr = {corr:.2f}\n p = {pvalue:.2f}' #cm/km
            ax.text(0.05, 0.85, text, transform=ax_right.transAxes, fontsize=14,
                        verticalalignment='top', zorder = 5, color='k')
            ax.set_xlim([0.5, 12.5])
            
            fig_count += 1

    for j in range(fig_count, nrows * ncols):
        axes[j].set_visible(False)

    if legend_display:
        axes[fig_count-1].legend(loc='upper left', fontsize=14)

    plt.subplots_adjust(hspace=0.5, wspace=0.5)
    plt.show()

    if return_fig:
        return fig

def plot_wse_profile(saved_result, reaches_gdf, vis_reaches, figsize, confluence_idx=None):
    '''
    saved_result : saved result, list of dict
    reaches_gdf : reaches dataframe, gdf
    vis_reaches : reaches to be plotted, list of reach_ids
    figsize: tuple
    confluence_idx : the index of the confluence reach (the reach downstream the confluence point), 0-based
    '''
    # slope seasonal change
    known_reachid = np.array([item['reach_id'] for item in saved_result])#所有河段的reachid列表
    vis_reach_lens = [reaches_gdf[reaches_gdf['reach_id'] == item]['reach_len'].values[0] for item in vis_reaches]

    collected_wse_df = []
    initia_distance = 0
    for i, vis_reach in enumerate(vis_reaches):
        try:
            reach_index = np.where(known_reachid == vis_reach)[0][0]
        except:
            initia_distance += vis_reach_lens[i]
            continue
        point_wse_df = saved_result[reach_index]['points_wse_result'].copy()

        point_wse_df.index = point_wse_df.index+initia_distance
        collected_wse_df.append(point_wse_df)
        
        #initia_distance += saved_result[reach_index]['reach_len']
        initia_distance += vis_reach_lens[i]

        if confluence_idx is not None:
            if i==confluence_idx:
                confluence_distance = initia_distance

    combined_wse_df = pd.concat(collected_wse_df, axis=0, sort=False)
    date_columns = [c for c in combined_wse_df.columns if isinstance(c, datetime.datetime)]

    valid_wse_df = combined_wse_df[date_columns]
    valid_wse_df = valid_wse_df.sort_index(axis=1)#1代表列排序

    date_columns = [c for c in valid_wse_df.columns if isinstance(c, datetime.datetime)]

    n_figs = len(date_columns)
    ncols=5
    nrows=ceil(n_figs/ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = axes.flatten()
    fig_count, total_count = 0, 0

    while total_count<n_figs:
        ax = axes[fig_count]
        selected_date_value = valid_wse_df[date_columns[total_count]]
        consecutive_count = 1

        if (~pd.isna(selected_date_value)).sum() >= 4:
            ax.plot(selected_date_value.index/1000, selected_date_value.values,'o-', color='orange', markersize=3)

            while 1:
                if total_count+consecutive_count < n_figs:
                    if date_columns[total_count+consecutive_count] - date_columns[total_count+consecutive_count-1] < datetime.timedelta(days=2):
                        next_date_value = valid_wse_df[date_columns[total_count+consecutive_count]]
                        if (~pd.isna(next_date_value)).sum() >= 4:
                            ax.plot(next_date_value.index/1000, next_date_value.values,'o-', color='blue', markersize=3)
                        consecutive_count += 1
                    else:
                        break
                else:
                    break

            ax.set_title(date_columns[total_count].date(), fontsize=14)

            #ax.set_xlabel('Distance (km)')
            #ax.set_ylabel('Water surface elevation (m)')
            #ax.set_xlim([distances_km.min()-10, distances_km.max()+10])
            ax.set_xlim([0, initia_distance/1000])
            ax.vlines(confluence_distance/1000,
                        0,
                        1,
                        transform=ax.get_xaxis_transform(),
                        color='k',      # 可选，指定线条颜色
                        linestyle='--') # 可选，指定线型
            ax.tick_params(labelsize=12)
            fig_count += 1
        
        total_count += consecutive_count

    for j in range(fig_count, nrows * ncols):
        axes[j].set_visible(False)

    plt.subplots_adjust(hspace=0.2, wspace=0.2)
    plt.show()
    return fig

def plot_cdf(plot_gdf, plot_column, lower_limit, upper_limit, figsize, xlabel, ylabel):
    '''
    plot_gdf : reaches dataframe, gdf
    plot_column : column to be plotted
    lower_limit : data within this limit will be plotted
    upper_limit : data within this limit will be plotted
    figsize : tuple
    '''
    data = plot_gdf[plot_column].dropna() #series
    data_analyzed = data[(data>lower_limit) & (data<upper_limit)]
    low_count = (data <= lower_limit).sum()

    print('具有有效值的总数目:', len(data))
    print(f'在范围内({lower_limit}, {upper_limit})的数目:', len(data_analyzed))

    data_analyzed_sort = np.sort(data_analyzed)
    cdf = (np.arange(1, len(data_analyzed_sort)+1) + low_count)/len(data)

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    ax.plot(data_analyzed_sort, cdf*100, linestyle='-', color='blue')
    ax.set_xlabel(xlabel, fontsize=16)
    ax.set_ylabel(ylabel, fontsize=16)
    ax.tick_params(labelsize=14)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    ax.hlines(50, lower_limit, upper_limit, colors='grey', linestyles='--', linewidth=1)
    ax.vlines(0, 0, 100, colors='grey', linestyles='--', linewidth=1)
    ax.scatter(np.median(data), 50, edgecolors='red', color='none', s=130, linewidths=2)
    ax.text(np.median(data)+30, 45, f'({np.median(data):.1f}, 50)', fontsize=16, color='red')
    ax.set_xlim([lower_limit, upper_limit])
    ax.set_ylim([0,100])
    ax.set_facecolor('none')

    plt.tight_layout()
    plt.show()

    return fig

def scatter_plot(x, y, ax, xmin, xmax):
    # x and y are pd.Series
    xy=np.vstack([x, y])
    z=gaussian_kde(xy)(xy)

    ax.scatter(x, y, c=z, s=10, edgecolor='none', cmap='jet')
    #slope, intercept, r_value, p_value, std_err = linregress(x, y)
    X = sm.add_constant(x)
    rlm = sm.RLM(y, X, M=sm.robust.norms.TukeyBiweight()).fit(maxiter=1000)
    intercept, slope = rlm.params.iloc[0], rlm.params.iloc[1]
    p_value = rlm.pvalues[1]
    #r_value = np.corrcoef(x, y)[0, 1]
    ax.plot([xmin, xmax], [slope*xmin+intercept, slope*xmax+intercept], 'r--')

    text = f'Slope: {slope:.2f}\n$p$: {p_value:.2f}'
    ax.text(0.2, 0.9, text, transform=ax.transAxes, fontsize=15, color='k',
        verticalalignment='top')
    ax.set_xlim([xmin, xmax])
    ax.tick_params(labelsize=14)
    return ax


#### for shapefile loading and saving
def parse_list_string(s):
    # from str "[]"" to list
    if not (isinstance(s, str) and s.startswith("[") and s.endswith("]")):
        return s
    # list
    inner = s[1:-1]
    if inner.strip() == "":
        return []

    out = []
    for v in inner.split(","):
        v = v.strip()
        if v == "NaN":
            out.append(np.nan)
        else:
            try:
                out.append(float(v))
            except ValueError:
                out.append(v)
    return out

def load_shp_safe(shp_path, map_path):
    # map_path: store long name corresponding to short name in shp file
    # str -> float and list
    gdf = gpd.read_file(shp_path) # short name

    with open(map_path, "r", encoding="utf-8") as f:
        field_map = json.load(f)
    # copy rge dict
    reverse = {k: v for k, v in field_map.items()}
    gdf = gdf.rename(columns=reverse) #short -> long

    for col in gdf.columns:
        if col == gdf.geometry.name:
            continue

        def restore(v):
            if v is None:
                return np.nan

            if isinstance(v, str):
                s = v.strip()
                if s.lower() == "nan":
                    return np.nan
                if s.startswith("[") and s.endswith("]"):
                    return parse_list_string(s)
                try:
                    return float(s)
                except ValueError:
                    return v  # 真正的字符串，原样保留
            return v
        gdf[col] = gdf[col].apply(restore)
    return gdf

def is_number(x):
    # digital number, 3, 4, 5
    return isinstance(x, numbers.Number) and not isinstance(x, bool)
def clean_scalar(x, precision=10):
    if x is None:
        return "NaN"
    if np.isnan(x):
        return "NaN"
    if is_number(x):
        return round(float(x), precision)
    return x
def clean_list(lst, precision=10):
    # list to string
    cleaned = []
    for v in lst:
        cv = clean_scalar(v, precision)
        cleaned.append(cv)
    return "[" + ",".join(str(v) for v in cleaned) + "]"
def clean_gdf_for_shp(gdf, precision=10):
    gdf = gdf.copy()
    for col in gdf.columns:
        if col == gdf.geometry.name:
            continue

        def clean_cell(v):
            if isinstance(v, list):
                return clean_list(v, precision)
            else:
                return clean_scalar(v, precision)
        gdf[col] = gdf[col].apply(clean_cell)
    return gdf

def random_field():
    return ''.join(random.choices(string.ascii_lowercase, k=8))

def save_shp_safe(gdf, shp_path, map_path, precision=10):
    gdf = clean_gdf_for_shp(gdf, precision)
    gdf["reach_id"] = gdf["reach_id"].astype(str)
    gdf = gdf.rename_geometry("geom") # why rename

    field_map = {}
    used = set() # short field for storage

    rename_dict = {}
    for col in gdf.columns:
        if col == gdf.geometry.name:
            continue

        new = random_field()
        while new in used:
            new = random_field()

        used.add(new)
        field_map[new] = col
        rename_dict[col] = new

    gdf = gdf.rename(columns=rename_dict) # long name to short name
    assert(all(len(c)<=10 for c in gdf.columns if c != gdf.geometry.name))
    gdf.to_file(shp_path, driver="ESRI Shapefile")

    with open(map_path, "w", encoding="utf-8") as f:
        json.dump(field_map, f, indent=2, ensure_ascii=False)

def save_as_pdf(save_path, saved_ax_list, fig):
    # save the fig to pdf file
    fig.savefig(
        save_path,
        dpi=1000,
        bbox_inches='tight',
        bbox_extra_artists=list(saved_ax_list),
        transparent=True,
    )
