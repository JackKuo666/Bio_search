import requests

def test_search(query: str, num_to_show: int = 5):
    """
    发送请求到 FastAPI 服务器，并打印搜索结果。
    """
    url = "http://127.0.0.1:8000/search"
    params = {"query": query, "num_to_show": num_to_show}

    try:
        response = requests.get(url, params=params)
        response.raise_for_status()  # 检查请求是否成功
        results = response.json()  # 解析 JSON
        print("✅ 搜索结果:")
        for i, result in enumerate(results, 1):
            print(f"{i}. {result['title']} ({result['doi']})")
    except requests.exceptions.RequestException as e:
        print(f"❌ 请求失败: {e}")

if __name__ == "__main__":
    test_query = "am"
    test_num_to_show = 3
    test_search(test_query, test_num_to_show)
