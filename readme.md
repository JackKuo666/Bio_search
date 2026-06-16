# 1. 依赖环境
```sh
python 3.11
conda activate bio_search
conda install faiss-gpu -c pytorch
pip install -r requirements.txt
conda activate bio_search
```
需要在项目文件夹下`.env`中设置：
```sh
OPENAI_API_KEY=sk-xxxx
OPENAI_BASE_URL=https://openai.xxxx
HF_TOKEN=hf_Xxxxx
```

# 2. 运行
```sh
python fast_api_bio_and_med_Rxiv_search.py
```

# 3. 测试
```sh
python test_api_search.py
```

# 4. 更新
```sh
cd data
sh run_auto_update_biorxiv.sh
sh run_auto_update_medrxiv.sh
run_combine_databases.sh
```

# todo:
更新：
[] search.py 中需要将hf的emb替换为本地emb

