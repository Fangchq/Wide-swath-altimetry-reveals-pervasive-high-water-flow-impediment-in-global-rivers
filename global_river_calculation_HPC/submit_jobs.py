# coding=utf-8
import os
import subprocess
import time
import logging
import geopandas as gpd
# import pandas as pd
# first: module load soft/anaconda3/config
# --- CONFIGURATION ---
# ||| 您可以在这里修改参数 |||
# -----------------------------
BASIN_INDEX = 2
BASIN_REACH_SHP = f'../utilities_file/basin_reach_shp/Basin_{BASIN_INDEX}_reaches.shp'
if not os.path.exists(BASIN_REACH_SHP):
    raise FileNotFoundError(f'The reach file for basin {BASIN_INDEX} does not exist.')
BASIN_REACHES = gpd.read_file(BASIN_REACH_SHP)

START_INDEX = 12800         # PYTHON-STYLE
END_INDEX = 13600 # len(BASIN_REACHES)
CHUNK_SIZE = 800            # 每个作业处理的数量
MAX_RETRIES = 3              # 单个作业提交失败的最大重试次数
RETRY_DELAY_SECONDS = 60     # 重试前的等待时间 (秒)
TEMPLATE_FILE = "job_template.sh"  # Slurm模板文件名
LOG_FILE = "submission.log"    # 日志文件名

# -----------------------------
# |||         结束配置         |||
# -----------------------------

# --- Set up logging ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)

def submit_slurm_job(job_script_path, job_name):
    """
    Submits a Slurm job and handles retries.
    Returns True on success, False on failure.
    """
    for attempt in range(MAX_RETRIES):
        try:
            logging.info(f"Attempt {attempt + 1}/{MAX_RETRIES} to submit job '{job_name}'...")
            result = subprocess.run(
                ['sbatch', job_script_path],
                check=True,         # Raise an exception if sbatch fails
                capture_output=True,
                text=True
            )
            # sbatch成功后会打印类似 "Submitted batch job 12345" 的信息
            job_id = result.stdout.strip().split()[-1]
            logging.info(f"SUCCESS: Job '{job_name}' submitted successfully. JOB ID: {job_id}")
            return True
        except FileNotFoundError:
            logging.error("sbatch command not found. Are you on a login node?")
            return False
        except subprocess.CalledProcessError as e:
            logging.error(f"FAIL: Failed to submit job '{job_name}'. sbatch returned an error.")
            logging.error(f"  - Stderr: {e.stderr.strip()}")
            if attempt < MAX_RETRIES - 1:
                logging.info(f"Retrying in {RETRY_DELAY_SECONDS} seconds...")
                time.sleep(RETRY_DELAY_SECONDS)
            else:
                logging.error(f"Gave up submitting job '{job_name}' after {MAX_RETRIES} attempts.")
                return False
    return False

def main():
    """
    Main function to generate and submit all jobs.
    """
    os.makedirs(f'./job_logs/basin{BASIN_INDEX}', exist_ok=True)
    os.makedirs(f'./job_scripts/basin{BASIN_INDEX}', exist_ok=True)
    if not os.path.exists(TEMPLATE_FILE):
        logging.error(f"Template file '{TEMPLATE_FILE}' not found. Exiting.")
        return

    with open(TEMPLATE_FILE, 'r') as f:
        template_content = f.read()

    successful_submissions = 0
    failed_submissions = 0

    for start_index in range(START_INDEX, END_INDEX, CHUNK_SIZE):
        end_index = min(start_index + CHUNK_SIZE, END_INDEX)
        job_name = f"SWOT_{start_index}-{end_index}"
        
        # # 创建一个独立的目录来存放每个作业的脚本
        # job_dir = f"./job_scripts/job_{start_index}_{end_index}"
        # os.makedirs(job_dir, exist_ok=True)
        
        # 替换模板中的占位符
        job_script_content = template_content.replace("__JOB_NAME__", job_name)
        job_script_content = job_script_content.replace("__START_INDEX__", str(start_index))
        job_script_content = job_script_content.replace("__END_INDEX__", str(end_index))
        job_script_content = job_script_content.replace("__BASIN_INDEX__", str(BASIN_INDEX))
        
        # 将生成的脚本写入文件
        job_dir = f'./job_scripts/basin{BASIN_INDEX}'
        job_script_path = os.path.join(job_dir, f"run_{start_index}_{end_index}.sh")
        with open(job_script_path, 'w') as f:
            f.write(job_script_content)
        
        # 提交作业
        if submit_slurm_job(job_script_path, job_name):
            successful_submissions += 1
        else:
            failed_submissions += 1
            
        time.sleep(1) # 短暂休眠，避免瞬间提交大量作业给Slurm造成太大压力

    logging.info("--- Submission Summary ---")
    logging.info(f"Successfully submitted: {successful_submissions} jobs")
    logging.info(f"Failed to submit: {failed_submissions} jobs")
    logging.info("--------------------------")


if __name__ == "__main__":
    main()