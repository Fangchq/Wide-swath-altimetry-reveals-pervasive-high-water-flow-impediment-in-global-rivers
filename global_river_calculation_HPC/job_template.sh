#!/bin/bash
#SBATCH -J __JOB_NAME__         # Job name, e.g., SWOT_1-1000
#SBATCH -p cnall                # Partition (queue) name, cnall is for full-node jobs
#SBATCH -N 1                    # Request one node
#SBATCH --exclusive
#SBATCH --ntasks=1    # Request 56 cores on the node
#SBATCH --cpus-per-task=56
#SBATCH --mem=0
#SBATCH -o ./job_logs/basin__BASIN_INDEX__/%x.out.%j # Standard output file (%x=job name, %j=job ID)
#SBATCH -e ./job_logs/basin__BASIN_INDEX__/%x.err.%j # Standard error file

# --- Environment Setup ---
# echo "Loading Anaconda environment..."
# module load soft/anaconda3/config

# If you have a specific conda environment, activate it here.
# Replace "your_env_name" with the actual name of your environment.
# conda activate your_env_name
# echo "Environment loaded."
CONDA_PATH="/home/longdi/WORK/miniconda3"
if [ -f "${CONDA_PATH}/etc/profile.d/conda.sh" ]; then
    source "${CONDA_PATH}/etc/profile.d/conda.sh"
else
    source "${CONDA_PATH}/bin/activate"
fi

conda activate gee_dask
cd /home/longdi/WORK/SWOT/code || { echo "Directory WORK/SWOT/code not found"; exit 1; }
ulimit -n 65535
# --- Execute the Python Script ---
echo "Starting job __JOB_NAME__ on node $(hostname)"
echo "Python path: $(which python)"
echo "Job script will run python SWOT_cal_main_ts1000.py with range __START_INDEX__ to __END_INDEX__ for Basin __BASIN_INDEX__"

python SWOT_cal_main_ts1000.py \
    --basin_index=__BASIN_INDEX__ \
    --reach_start_index=__START_INDEX__ \
    --reach_end_index=__END_INDEX__ \
    --use_core_num=35

echo "Job __JOB_NAME__ finished."