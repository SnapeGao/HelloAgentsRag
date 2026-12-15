"""HelloAgents-RAG 包的标记文件。

用途：
    只要一个目录下有 __init__.py，Python 就会把该目录当作「包」，
    从而允许 `from src.cli import main` 这样的包内导入。

本文件当前不需要写任何逻辑：
    - 不需要在这里 import graph / ingest，避免 import 时触发昂贵的
      向量库加载（FAISS.load_local）和网络客户端初始化；
    - 各模块自行在需要时初始化资源。
"""
