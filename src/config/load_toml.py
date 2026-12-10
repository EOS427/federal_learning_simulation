import tomllib
from pathlib import Path

'''
加载toml配置文件
tool:工具名
返回工具
'''
def load_tool(tool):
    # __file__ = .../reproduction/src/config/load_toml.py
    # parent.parent.parent = .../reproduction (项目根目录)
    pyproject_path = Path(__file__).resolve().parent.parent.parent / "pyproject.toml"
    with open(pyproject_path, "rb") as file:
        data = tomllib.load(file)

    config = data.get(f"{tool}", {})
    return config
