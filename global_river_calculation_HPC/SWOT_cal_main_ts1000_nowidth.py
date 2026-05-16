import os
import numpy as np
import pandas as pd
import geopandas as gpd
# import matplotlib.pyplot as plt
import datetime
import warnings
import pickle
# print('load partial packages')
import netCDF4 as nc
import xarray as xr
import multiprocessing as mp
from tqdm import tqdm
import re
import argparse
import shutil
import gc

from reach_processing_utils_nowidth import process_reach, setup_worker_logging
import logging
warnings.filterwarnings('ignore')

def extract_datetime_from_path(path):
    """Extract date from SWOT file path"""
    file_name = os.path.basename(path)
    date_str = file_name[51:66]  # 20231201T125926
    return datetime.datetime.strptime(date_str, "%Y%m%dT%H%M%S")

def main():
    # --- Input arguments ---
    parser = argparse.ArgumentParser(description='Arguments for SWOT reach calculation')
    parser.add_argument('--basin_index', type=int, default=0,
                        help='Basin index (1-based, python style)')
    parser.add_argument('--reach_start_index', type=int, default=0,
                        help='Start index for processing reaches (1-based, python style)')
    parser.add_argument('--reach_end_index', type=int, default=None,
                        help='End index for processing reaches (1-based, python style)')
    parser.add_argument('--use_core_num', type=int, default=1,
                        help='Number of cores to use for multiprocessing')

    args = parser.parse_args()
    basin_index = args.basin_index
    reach_start_index = args.reach_start_index
    reach_end_index = args.reach_end_index

    # 【Safety Fix】
    use_core_num = min(args.use_core_num, 56)
    print(f"【Safety Mode】Restricting core usage to {use_core_num}.")

    # --- Reach loading ---
    raster_folders = [f'../SWOT_raster_file/Raster_L2_VersionC/combined_tif/basin{basin_index}',
                      f'../SWOT_raster_file/Raster_L2_VersionD/combined_tif/basin{basin_index}']
    reach_path = f'../utilities_file/basin_reach_shp/Basin_{basin_index}_reaches.shp'
    if not os.path.exists(reach_path):
        raise ValueError(f"【Main】Basin{basin_index} does not exist!")

    reaches_gdf = gpd.read_file(reach_path)
    reach_num = len(reaches_gdf)
    if (reach_end_index is None) | (reach_end_index > reach_num):
        reach_end_index = reach_num

    if reach_end_index <= reach_start_index:
        raise ValueError(f"【Main】reach_end_index should be greater than reach_start_index, now reach_end_index({reach_end_index}) <= reach_start_index({reach_start_index})")

    # # --- Ice flag ---
    # SWORD_folder = '../utilities_file/SWORD_database'
    # SWORD_files = os.listdir(SWORD_folder)
    # SWORD_paths = [os.path.join(SWORD_folder, item) for item in SWORD_files if item.endswith('.nc')]
    # SWORD_reachids = []
    # SWORD_iceflags = []

    # for path in SWORD_paths:
    #     with nc.Dataset(path, 'r') as nc_ds:
    #         reaches_group = nc_ds.groups['reaches']
    #         SWORD_reachids.append(reaches_group.variables['reach_id'][:]) 
    #         SWORD_iceflags.append(reaches_group.variables['iceflag'][:]) 
    # SWORD_reachids = np.concatenate(SWORD_reachids) 
    # SWORD_iceflags = np.concatenate(SWORD_iceflags, axis=1) 

    # --- Wet season ---
    wet_season_path = '../utilities_file/wet_season.nc'
    # wet_ds = xr.open_dataset(wet_season_path)
    # wet_ds['lon'] = [item - 360 if item > 180 else item for item in wet_ds['lon'].values] 

    # --- Result storing preparation ---
    interval = 1000 # m
    save_folder = f'../result/basin{basin_index}/log'
    os.makedirs(save_folder, exist_ok=True)

    # Create a dedicated temp folder to avoid clutter
    temp_save_folder = f'../result/basin{basin_index}/temp_results_{reach_start_index}_{reach_end_index}'
    if os.path.exists(temp_save_folder):
        shutil.rmtree(temp_save_folder) # Clean up old runs
    os.makedirs(temp_save_folder, exist_ok=True)

    log_saved_path = os.path.join(save_folder, f'processing_reaches_{reach_start_index}-{reach_end_index}.log')
    setup_worker_logging(log_saved_path)
    logging.info('【Main】Start computering......')

    # --- Raster file path searching ---
    duplicate_record = {}
    reference_priority = {'PIC':1, 'PGC':2, 'PID':3, 'PGD':4}
    for raster_folder in raster_folders:
        for root, dirs, files in os.walk(raster_folder):
            for fname in files:
                if (fname.endswith('.tif')) & ('final_mask' not in fname):
                    date_str = fname[51:66]
                    date_obj = datetime.datetime.strptime(date_str, "%Y%m%dT%H%M%S")
                    pattern = r'_P\w+_\w+_'
                    file_version_character = re.search(pattern, fname)[0] 

                    grant_version = file_version_character[1:4]
                    update_id = int(file_version_character[4])
                    granule_id = int(file_version_character[6:8])
                    record = {'path':os.path.join(root, fname), 
                              'grant_version':grant_version,
                              'update_id':update_id,
                              'granule_id':granule_id}

                    if date_obj not in duplicate_record.keys():
                        duplicate_record[date_obj] = record
                    else:
                        baseline_record = duplicate_record[date_obj]
                        baseline_priority = reference_priority[baseline_record['grant_version']]

                        if reference_priority[grant_version] > baseline_priority:
                            duplicate_record[date_obj] = record
                        elif reference_priority[grant_version] == baseline_priority:
                            if update_id > baseline_record['update_id']:
                                duplicate_record[date_obj] = record
                            elif update_id == baseline_record['update_id']:
                                if granule_id > baseline_record['granule_id']:
                                    duplicate_record[date_obj] = record

    file_paths = [item['path'] for item in duplicate_record.values()]
    file_paths = sorted(file_paths)
    file_df = pd.DataFrame({'path': file_paths})
    file_df['time'] = file_df['path'].apply(extract_datetime_from_path)
    file_df = file_df.sort_values(by='time').reset_index(drop=True) 

    unique_files = file_df['path'].values

    # --- Formal computing ---
    constant_params = {
            'interval': interval,
            'unique_files': unique_files,
            'log_saved_path': log_saved_path,
            'use_width_mask': True,
        }

    args_list = [
        (idx, row, constant_params, wet_season_path) 
        for idx, row in reaches_gdf.iterrows()
    ]
    args_list = args_list[reach_start_index:reach_end_index]

    logging.info(f"【Main】Starting parallel processing reaches {reach_start_index}-{reach_end_index} "
                 f"with {use_core_num} cores (Safe Mode).")

    # Delete previous legacy
    # process_var_folder = f'../SWOT_raster_file'
    # for process_reachid in [row.get('reach_id') for _, row, _, _ in args_list]:
    #     curve_path = os.path.join(process_var_folder, 'curve_result', f'basin{basin_index}', f'reach_{int(process_reachid)}.pkl')
    #     width_path = os.path.join(process_var_folder, 'width_result', f'basin{basin_index}', f'reach_{int(process_reachid)}.pkl')
    #     mask_folder = os.path.join(process_var_folder, 'river_mask', f'basin{basin_index}', f'{int(process_reachid)}')

    #     if os.path.exists(curve_path):
    #         os.remove(curve_path)
    #     if os.path.exists(width_path):
    #         os.remove(width_path)
    #     if os.path.exists(mask_folder):
    #         shutil.rmtree(mask_folder)

    # === Optimization for Memory Safety ===
    batch_size = 50  # Reduced batch size for safety
    saved_result = []
    batch_id = 0
    processed_count = 0

    # maxtasksperchild=1 is crucial! It kills the worker process after every task
    # to release memory back to the OS.
    with mp.Pool(processes=use_core_num, maxtasksperchild=1) as pool: #maxtasksperchild=1, restart the process
        with tqdm(total=len(args_list), desc='Processing Reaches') as pbar:
            
            # Using imap_unordered for speed
            for result in pool.imap_unordered(process_reach, args_list):
                if result:
                    saved_result.append(result)
                pbar.update()
                processed_count += 1

                # --- Batch Saving Logic ---
                if processed_count % batch_size == 0:
                    if len(saved_result) > 0:
                        temp_save_path = os.path.join(temp_save_folder, f'batch_{reach_start_index}_{batch_id}.pkl')
                        try:
                            with open(temp_save_path, 'wb') as f:
                                pickle.dump(saved_result, f, protocol=pickle.HIGHEST_PROTOCOL)
                            
                            # Clear memory immediately
                            saved_result = []
                            gc.collect() 
                            batch_id += 1
                            
                        except Exception as e:
                            raise IOError(f"Error saving batch {batch_id}: {e}")

    # --- Save Remaining Results ---
    if saved_result: 
        temp_save_path = os.path.join(temp_save_folder, f'batch_{reach_start_index}_final.pkl')
        try:
            with open(temp_save_path, 'wb') as f:
                pickle.dump(saved_result, f, protocol=pickle.HIGHEST_PROTOCOL)
            saved_result = []
            gc.collect()
        except Exception as e:
            raise IOError(f"Error saving final batch {batch_id}: {e}")

    # --- Merge All Batches ---
    logging.info("Merging temporary batch files...")
    final_results = []
    
    # Filter only files relevant to this specific run range
    temp_files = sorted([f for f in os.listdir(temp_save_folder) if f.startswith(f'batch_{reach_start_index}')])
    
    for fname in temp_files:
        path = os.path.join(temp_save_folder, fname)
        try:
            with open(path, 'rb') as f:
                batch_data = pickle.load(f)
                final_results.extend(batch_data)
        except Exception as e:
            raise IOError(f"Corrupted batch file {fname}, skipping. Error: {e}")

    logging.info(f"【Main】Finished processing reaches {reach_start_index}-{reach_end_index}. "
                 f"Successfully processed {len(final_results)} out of {len(args_list)} reaches.")

    # --- Save Final File ---
    # Save to the parent directory of 'log' folder
    save_path = os.path.join(os.path.dirname(save_folder), f'reach_result_{reach_start_index}-{reach_end_index}.pkl')
    with open(save_path, 'wb') as f:
        pickle.dump(final_results, f, protocol=pickle.HIGHEST_PROTOCOL)

    # --- Cleanup ---
    # Only delete temp folder if it exists
    if os.path.exists(temp_save_folder):
        shutil.rmtree(temp_save_folder)
        logging.info("Temporary files cleaned up.")


if __name__ == '__main__':
    main()