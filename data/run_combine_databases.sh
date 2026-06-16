export CUDA_VISIBLE_DEVICES=0,1
nohup python combine_databases.py 2>&1 > log_combine_databases.py.txt &
