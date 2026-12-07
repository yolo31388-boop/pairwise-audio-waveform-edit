# pairwise-audio-waveform-edit

## 领域

应用开发

## 主题

音频波形选区编辑

## 说明

选区按采样、剪切按拼接、撤销按栈。

## 目录

- `web/__init__.py`
- `web/waveform.py`：15 个待实现函数，当前全部抛出 `NotImplementedError`
- `tests/test_waveform.py`：15 个参数化用例
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q
```

初始状态：15 个用例全部失败。
