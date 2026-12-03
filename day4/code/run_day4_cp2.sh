#!/bin/bash
# Ngày 4 — chạy lại 2 kịch bản có lưu log từng phòng (14 ngày) để vẽ Critical Points bộ 2 cho các bộ PID của Chiến
source ~/kaggle/starter-kit/.venv/bin/activate
cd ~/kaggle
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SC="building_train_1/fairbanks_1 building_train_2/singapore_1"
COMMON="--split dev --steps 4032 --only $SC --workers 2 --save-zones"
python day3_ablation.py --name d4z_pid_water --builtin pid_water $COMMON &
python day3_ablation.py --name d4z_precond60 --policy-file chien_day4_policies.py --class Precondition60PID $COMMON &
python day3_ablation.py --name d4z_shutdown --policy-file chien_day4_policies.py --class ChienShutdown $COMMON &
python day3_ablation.py --name d4z_heatcap_opt --policy-file chien_day4_policies.py --class ChienHeatCapOpt $COMMON &
wait
python day4_critical_points_morning.py --split dev --steps 4032 --policies d4z_pid_water d4z_precond60 d4z_shutdown d4z_heatcap_opt
echo CP2_DONE
