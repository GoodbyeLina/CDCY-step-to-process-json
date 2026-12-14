"""通用文件完整性校验与几何面唯一映射辅助模块（仅依赖 Python 标准库）。

职责：
- 提供文件 SHA-256 校验和计算与 UTF-8 JSON 读写工具；
- 提供基于几何签名的“预测面 <-> 参考面”双向唯一映射，避免因不同解析器的拓扑遍历顺序差异导致错配。

输入：
- 文件路径、JSON 数据对象，以及预测面/参考面的几何签名字典。

输出：
- 十六进制 SHA-256 摘要、解析后的 JSON 对象、落盘 JSON 文件，以及一一对应的面索引映射字典。
"""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path


def sha(path):
    """计算指定文件的 SHA-256 哈希摘要。

    参数：
        path (str | Path): 目标文件路径。
    返回值：
        str: 64 位小写十六进制 SHA-256 字符串。
    前置假设：
        目标文件存在且可读。
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    """以兼容 UTF-8 BOM 的方式读取并解析 JSON 文件。

    参数：
        path (str | Path): JSON 文件路径。
    返回值：
        Any: 反序列化后的 Python 对象。
    前置假设：
        文件内容为合法的 UTF-8（可带 BOM）JSON。
    """
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path,data):
    """将数据格式化为 UTF-8 JSON 写入磁盘（自动创建父目录，禁止 NaN/Infinity）。

    参数：
        path (str | Path): 输出 JSON 文件路径。
        data (Any): 待序列化的 Python 数据结构。
    返回值：
        None
    前置假设：
        data 中不包含 NaN 或 Infinity 浮点值（allow_nan=False 会直接报错以保证下游数值安全）。
    """
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def unique_mapping(predicted,reference):
    """基于几何签名建立预测面与参考面之间的双向唯一映射。

    注意：严禁通过面索引顺序推断同一性，因为 AAGNet 与 OCCT/STEP 解析器的面遍历顺序可能不同。

    参数：
        predicted (dict[int, dict]): 预测侧几何签名表，键为预测面索引，值包含 'kind'（曲面类型）与 'values'（不变量数值列表）。
        reference (dict[int, tuple[str, list[float] | None]]): 参考侧几何签名表，键为几何面 ID，值为 (曲面类型, 不变量数值列表)。
    返回值：
        dict[int, int]: 预测面索引到参考面 ID 的双射字典。
    前置假设：
        predicted 与 reference 描述的是同一拓扑实体的完整面集合，且各面几何签名在给定容差下可唯一区分；
        若存在多解或漏配则抛出 ValueError，拒绝静默错配。
    """
    candidates={}
    for i,s in predicted.items():
        options=[]
        for j,(kind,values) in reference.items():
            # 曲面类型、空值及不变量维度必须严格一致，才能进入数值容差比对
            if kind!=s['kind'] or values is None or len(values)!=len(s['values']):
                continue
            # 使用相对容差 1e-7 与绝对容差 1e-5 容忍不同内核导出/反序列化引入的微小浮点漂移
            if all(math.isclose(a,b,rel_tol=1e-7,abs_tol=1e-5) for a,b in zip(values,s['values'])):
                options.append(j)
        candidates[i]=options
    # 统计每个参考面被候选命中的次数，确保反向也唯一（防止对称面或重合面产生多对一冲突）
    counts=Counter(j for row in candidates.values() for j in row)
    result={i:row[0] for i,row in candidates.items() if len(row)==1 and counts[row[0]]==1}
    if len(result)!=len(predicted) or len(set(result.values()))!=len(reference):
        raise ValueError(f'Ambiguous/incomplete face mapping: {len(result)}/{len(predicted)}, reference {len(reference)}')
    return result
