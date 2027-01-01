"""自建训练语料生成器。

所有样本由人工编写的句式模板组合生成，不依赖任何外部数据集或在线模型，
也不包含本机路径、账号或真实业务数据。标签体系与运行时/tools.py 一一对应。
"""
from __future__ import annotations

import random
from typing import Dict, List, Tuple

INTENTS = ["chat", "tool", "agent", "system"]
TOOLS = [
    "none",
    "get_time",
    "calculator",
    "list_dir",
    "read_file",
    "system_info",
    "echo",
    "discover_agents",
    "list_agents",
    "enable_agent",
    "disable_agent",
    "dispatch_agent",
]
TEMPLATES = [
    "none",
    "greeting",
    "identity",
    "capability",
    "thanks",
    "bye",
    "help",
    "smalltalk",
    "unknown",
]

Sample = Dict[str, str]

# 每个条目：(基础句式列表, intent, tool, template)
_GROUPS: List[Tuple[List[str], str, str, str]] = [
    # --- 对话：问候 ---
    ([
        "你好", "您好", "嗨", "哈喽", "早上好", "下午好", "晚上好",
        "hello", "hi", "hey", "你好呀", "在吗", "在不在",
    ], "chat", "none", "greeting"),
    # --- 对话：身份 ---
    ([
        "你是谁", "你叫什么名字", "介绍一下你自己", "说说你是谁",
        "who are you", "你的名字是什么", "你是什么模型", "你是怎么训练出来的",
        "你的模型有多大", "你用了什么框架", "你是大模型吗",
    ], "chat", "none", "identity"),
    # --- 对话：能力 ---
    ([
        "你能做什么", "你有什么功能", "有哪些能力", "支持什么工具",
        "你能调用工具吗", "能帮我做些什么", "你支持哪些操作",
        "what can you do", "介绍一下你的能力", "你能管理 agent 吗",
        "你会不会调用工具", "你能读文件吗",
    ], "chat", "none", "capability"),
    # --- 对话：感谢 ---
    ([
        "谢谢", "谢谢你", "感谢", "多谢了", "辛苦了", "太棒了谢谢",
        "thanks", "thank you", "好的谢谢", "明白了谢谢",
    ], "chat", "none", "thanks"),
    # --- 对话：告别 ---
    ([
        "再见", "拜拜", "晚安", "先这样", "下次聊", "我走了",
        "bye", "goodbye", "see you", "先下线吧",
    ], "chat", "none", "bye"),
    # --- 对话：帮助 ---
    ([
        "帮助", "怎么用", "使用说明", "给我一些示例", "能做什么指令",
        "help", "怎么使用你", "有什么命令", "给我点提示", "怎么开始",
    ], "chat", "none", "help"),
    # --- 对话：闲聊 ---
    ([
        "今天天气不错", "有点累", "最近在忙项目", "聊会儿天吧",
        "你觉得怎么样", "讲个笑话", "随便聊聊", "我有点饿",
        "how are you", "今天真忙", "来点轻松的",
    ], "chat", "none", "smalltalk"),
    # --- 工具：时间 ---
    ([
        "现在几点了", "当前时间", "告诉我现在的时间", "今天几号",
        "现在是什么时候", "几点了", "查一下时间", "当前日期是什么",
        "what time is it", "get current time", "今天日期", "现在几时",
    ], "tool", "get_time", "none"),
    # --- 工具：计算器 ---
    ([
        "算一下 1+1", "计算 2*3+4", "帮我算 100/5", "12乘以3等于多少",
        "算算 (8+2)*5", "100-37 是多少", "2的10次方", "算一下 3.14*2",
        "calculate 25*4", "帮我计算 7+8", "加法 6+9", "求 99/11",
    ], "tool", "calculator", "none"),
    # --- 工具：列目录 ---
    ([
        "列出当前目录", "看看目录里有什么", "查看文件夹", "列一下文件",
        "显示当前路径内容", "ls 一下", "有哪些文件", "浏览目录",
        "list files", "列出桌面文件", "看看这个文件夹", "目录内容是什么",
    ], "tool", "list_dir", "none"),
    # --- 工具：读文件 ---
    ([
        "读一下 README.md", "读取文件内容", "打开 config.json", "看看这个文件",
        "帮我读 test.txt", "查看 notes.md 的内容", "读取一下配置",
        "read file", "把 a.txt 内容给我", "这个文件内容是什么", "读文件 setup.py",
    ], "tool", "read_file", "none"),
    # --- 工具：系统信息 ---
    ([
        "系统信息", "看看运行状态", "运行时状态", "查看内存和磁盘",
        "现在有多少 agent", "有哪些工具可用", "运行时是什么版本",
        "system info", "查看本机环境", "runtime status", "机器配置是什么",
    ], "tool", "system_info", "none"),
    # --- 工具：echo ---
    ([
        "重复一下 你好世界", "回显 hello", "复述这句话", "echo 测试",
        "把这段话原样返回", "重复我说的话 abc", "回显一段文字",
    ], "tool", "echo", "none"),
    # --- Agent：发现 ---
    ([
        "扫描本机 agent", "发现本机所有 agent", "查找本机 agent", "扫描一下 agent",
        "有哪些本机 agent", "detect agents", "discover agents", "找找我的 agent",
        "扫描有哪些智能体", "发现可用 agent", "检查一下本机的 agent",
    ], "agent", "discover_agents", "none"),
    # --- Agent：列表 ---
    ([
        "列出 agent", "显示 agent 列表", "我有哪些 agent", "查看已登记的 agent",
        "list agents", "所有 agent", "看看 agent 清单", "agent 列表",
        "已启用哪些 agent", "列一下智能体", "show agents",
    ], "agent", "list_agents", "none"),
    # --- Agent：启用 ---
    ([
        "启用 agent main", "启动 support agent", "打开 editor", "把 qa 设为启用",
        "enable agent work", "激活 product agent", "让 byteplus 生效",
        "启用这个 agent", "打开 misc 智能体", "开启 agent",
    ], "agent", "enable_agent", "none"),
    # --- Agent：停用 ---
    ([
        "停用 agent main", "关闭 support agent", "禁用 editor", "把 qa 设为停用",
        "disable agent work", "停用 product agent", "关闭 byteplus",
        "禁用这个 agent", "关掉 misc 智能体", "停用 agent",
    ], "agent", "disable_agent", "none"),
    # --- Agent：派发 ---
    ([
        "派发任务给 main", "让 support 处理这个任务", "把任务交给 qa",
        "dispatch to editor", "分配给 work agent", "让 product 去做",
        "派给 agent main 帮我检查一下", "交给 byteplus 处理", "下发任务给 misc",
        "请 main agent 执行", "委派任务给 support",
    ], "agent", "dispatch_agent", "none"),
    # --- 系统控制 ---
    ([
        "清空会话", "重新开始", "重置对话", "新建会话", "clear session",
        "停止当前任务", "取消", "退出", "quit", "reset",
    ], "system", "none", "none"),
]

_PREFIXES = [
    "", "请", "帮我", "麻烦", "能不能", "可以", "我想", "现在", "帮我一下", "麻烦你",
    "我想知道", "帮我查一下", "能不能帮我", "请问", "可否", "来", "给我", "替我",
    "有空的话", "顺便", "立刻", "马上", "试着", "你帮我",
]
_SUFFIXES = [
    "", "。", "！", "呀", "一下", "吧", "谢谢", "呢", "，可以吗", "行不行",
    "哈", "哟", "～", "，麻烦了", "谢谢啦", "可以吗", "呗", "啊",
]


def build_corpus(seed: int = 42, augment: int = 12) -> List[Sample]:
    """生成语料。返回带 group 字段的样本（用于分组划分 train/val）。"""
    rng = random.Random(seed)
    samples: List[Sample] = []
    for gid, (bases, intent, tool, template) in enumerate(_GROUPS):
        for bi, base in enumerate(bases):
            variants = {base}
            for _ in range(augment):
                pre = rng.choice(_PREFIXES)
                suf = rng.choice(_SUFFIXES)
                variants.add(pre + base + suf)
            for text in sorted(variants):
                samples.append(
                    {
                        "text": text,
                        "intent": intent,
                        "tool": tool,
                        "template": template,
                        # 按「基础句式」分组：同一句式的变体不跨 train/val，
                        # 但每个意图/工具类别在两边都有覆盖，评估真实泛化。
                        "group": "g%02d_%02d" % (gid, bi),
                    }
                )
    return samples


def split_grouped(samples: List[Sample], val_ratio: float = 0.2, seed: int = 7):
    """按句式组划分 train/val，防止同一句式的变体同时出现在两边导致虚高准确率。"""
    groups = sorted(set(s["group"] for s in samples))
    rng = random.Random(seed)
    rng.shuffle(groups)
    n_val = max(1, int(round(len(groups) * val_ratio)))
    val_groups = set(groups[:n_val])
    train = [s for s in samples if s["group"] not in val_groups]
    val = [s for s in samples if s["group"] in val_groups]
    return train, val
