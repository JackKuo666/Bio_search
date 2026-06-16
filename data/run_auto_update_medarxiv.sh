export CUDA_VISIBLE_DEVICES=0,1
nohup python update_database_medarxiv.py 2>&1 > log_update_database_medarxiv.py.txt &
