"""
GRPO 奖励函数库
===============================

一组经过实战检验的奖励函数集合，适用于常见的 GRPO 训练场景。
复制并根据你的具体用例进行调整。

分类：
- 正确性奖励（可验证任务）
- 格式奖励（结构化输出）
- 长度奖励（冗长度控制）
- 风格奖励（质量和语气）
- 组合奖励（多目标）
"""

import re
from typing import List, Any

# ==================== 正确性奖励 ====================

def exact_match_reward(prompts, completions, answer, **kwargs) -> List[float]:
    """
    精确匹配答案的二元奖励。
    适用于：数学问题、事实问答、代码输出

    权重：2.0（最高优先级）
    """
    responses = [comp[0]['content'] for comp in completions]
    extracted = [extract_answer(r) for r in responses]
    return [2.0 if ans.strip() == gt.strip() else 0.0
            for ans, gt in zip(extracted, answer)]

def fuzzy_match_reward(prompts, completions, answer, **kwargs) -> List[float]:
    """
    相似答案的部分奖励。
    适用于：开放式答案、摘要

    权重：1.0
    """
    from difflib import SequenceMatcher

    responses = [comp[0]['content'] for comp in completions]
    extracted = [extract_answer(r) for r in responses]

    rewards = []
    for ans, gt in zip(extracted, answer):
        similarity = SequenceMatcher(None, ans.lower(), gt.lower()).ratio()
        rewards.append(similarity)

    return rewards

def numeric_correctness_reward(prompts, completions, answer, tolerance=0.01, **kwargs) -> List[float]:
    """
    对容差范围内的数值答案给予奖励。
    适用于：数学、物理、工程问题

    权重：2.0
    """
    responses = [comp[0]['content'] for comp in completions]
    extracted = [extract_answer(r) for r in responses]

    rewards = []
    for ans, gt in zip(extracted, answer):
        try:
            ans_num = float(ans.replace(',', ''))
            gt_num = float(gt.replace(',', ''))
            if abs(ans_num - gt_num) / max(abs(gt_num), 1e-8) <= tolerance:
                rewards.append(2.0)
            else:
                rewards.append(0.0)
        except:
            rewards.append(0.0)

    return rewards

def code_execution_reward(prompts, completions, test_cases, **kwargs) -> List[float]:
    """
    执行代码并对照测试用例进行验证。
    适用于：代码生成任务

    权重：2.0
    """
    responses = [comp[0]['content'] for comp in completions]
    extracted_code = [extract_code_block(r) for r in responses]

    rewards = []
    for code in extracted_code:
        try:
            # 执行代码（沙箱环境！）
            passed = run_test_cases(code, test_cases)
            rewards.append(2.0 if passed else 0.0)
        except:
            rewards.append(0.0)

    return rewards

# ==================== 格式奖励 ====================

def strict_xml_format_reward(completions, **kwargs) -> List[float]:
    """
    严格的 XML 格式：精确的换行和空格。
    适用于：格式必须完全指定的场景

    权重：0.5
    """
    pattern = r'^<reasoning>\n.*?\n</reasoning>\n<answer>\n.*?\n</answer>\n$'
    responses = [comp[0]['content'] for comp in completions]
    matches = [re.match(pattern, r, re.DOTALL) for r in responses]
    return [0.5 if match else 0.0 for match in matches]

def soft_xml_format_reward(completions, **kwargs) -> List[float]:
    """
    宽松的 XML 格式：允许空白字符变化。
    适用于：结构比精确空格更重要的场景

    权重：0.5
    """
    pattern = r'<reasoning>.*?</reasoning>\s*<answer>.*?</answer>'
    responses = [comp[0]['content'] for comp in completions]
    matches = [re.search(pattern, r, re.DOTALL) for r in responses]
    return [0.5 if match else 0.0 for match in matches]

def json_format_reward(completions, **kwargs) -> List[float]:
    """
    对有效的 JSON 输出给予奖励。
    适用于：结构化数据提取、API 响应

    权重：0.5
    """
    import json

    responses = [comp[0]['content'] for comp in completions]
    rewards = []

    for r in responses:
        try:
            json.loads(r)
            rewards.append(0.5)
        except:
            rewards.append(0.0)

    return rewards

def incremental_format_reward(completions, tags=['reasoning', 'answer'], **kwargs) -> List[float]:
    """
    对每个必需标签给予部分奖励。
    适用于：训练模型逐步学习格式

    权重：sum(0.125 * num_tags * 2) = 2个标签最高0.5
    """
    responses = [comp[0]['content'] for comp in completions]
    rewards = []

    for r in responses:
        score = 0.0
        for tag in tags:
            if f'<{tag}>' in r:
                score += 0.125
            if f'</{tag}>' in r:
                score += 0.125

        # 对最后一个闭合标签后的额外内容进行惩罚
        if f'</{tags[-1]}>' in r:
            extra = r.split(f'</{tags[-1]}>')[-1].strip()
            score -= len(extra) * 0.001

        rewards.append(score)

    return rewards

# ==================== 长度奖励 ====================

def ideal_length_reward(completions, ideal_tokens=100, **kwargs) -> List[float]:
    """
    对接近理想长度的响应给予奖励。
    适用于：控制冗长度

    权重：0.3
    """
    responses = [comp[0]['content'] for comp in completions]
    rewards = []

    for r in responses:
        length = len(r.split())
        distance = abs(length - ideal_tokens)
        # 类高斯奖励，在理想长度处达到峰值
        reward = 0.3 * max(0, 1 - distance / ideal_tokens)
        rewards.append(reward)

    return rewards

def min_length_reward(completions, min_tokens=50, **kwargs) -> List[float]:
    """
    对过短的响应进行惩罚。
    适用于：确保详细解释

    权重：0.2
    """
    responses = [comp[0]['content'] for comp in completions]
    rewards = []

    for r in responses:
        length = len(r.split())
        reward = 0.2 if length >= min_tokens else -0.2
        rewards.append(reward)

    return rewards

def max_length_penalty(completions, max_tokens=500, **kwargs) -> List[float]:
    """
    对过长的响应进行惩罚。
    适用于：防止冗长

    权重：违反时 -0.3
    """
    responses = [comp[0]['content'] for comp in completions]
    rewards = []

    for r in responses:
        length = len(r.split())
        reward = -0.3 if length > max_tokens else 0.0
        rewards.append(reward)

    return rewards

# ==================== 风格奖励 ====================

def reasoning_quality_reward(completions, **kwargs) -> List[float]:
    """
    对包含逻辑连接词的详细推理给予奖励。
    适用于：提升思维链质量

    权重：0.3
    """
    logical_words = ['therefore', 'thus', 'because', 'since', 'consequently',
                     'first', 'second', 'next', 'finally', 'however']

    responses = [comp[0]['content'] for comp in completions]
    rewards = []

    for r in responses:
        reasoning = extract_xml_tag(r, 'reasoning').lower()
        # 计算逻辑连接词数量
        count = sum(1 for word in logical_words if word in reasoning)
        # 按长度归一化
        score = min(0.3, count * 0.05)
        rewards.append(score)

    return rewards

def citation_reward(completions, **kwargs) -> List[float]:
    """
    对包含引用或参考文献的响应给予奖励。
    适用于：研究任务、事实核查

    权重：0.2
    """
    citation_patterns = [
        r'\[\d+\]',           # [1], [2]
        r'\([A-Z][a-z]+,?\s+\d{4}\)',  # (Smith, 2020)
        r'according to',
        r'as stated in',
    ]

    responses = [comp[0]['content'] for comp in completions]
    rewards = []

    for r in responses:
        has_citation = any(re.search(pattern, r) for pattern in citation_patterns)
        rewards.append(0.2 if has_citation else 0.0)

    return rewards

def no_repetition_penalty(completions, **kwargs) -> List[float]:
    """
    对重复文本（相同短语重复）进行惩罚。
    适用于：提升输出多样性

    权重：重复时 -0.3
    """
    responses = [comp[0]['content'] for comp in completions]
    rewards = []

    for r in responses:
        words = r.lower().split()
        # 检查重复的三元组
        trigrams = [' '.join(words[i:i+3]) for i in range(len(words)-2)]
        unique_ratio = len(set(trigrams)) / max(len(trigrams), 1)

        reward = -0.3 if unique_ratio < 0.7 else 0.0
        rewards.append(reward)

    return rewards

# ==================== 组合奖励 ====================

def math_problem_reward(prompts, completions, answer, **kwargs) -> List[float]:
    """
    数学问题的组合奖励：格式 + 正确性。
    自动平衡多个目标。

    权重：总计 2.5
    """
    format_rewards = soft_xml_format_reward(completions)
    correctness_rewards = exact_match_reward(prompts, completions, answer)

    return [f + c for f, c in zip(format_rewards, correctness_rewards)]

def code_generation_reward(prompts, completions, test_cases, **kwargs) -> List[float]:
    """
    代码的组合奖励：格式 + 执行 + 风格。

    权重：总计 2.7
    """
    code_format_rewards = code_block_format_reward(completions)
    execution_rewards = code_execution_reward(prompts, completions, test_cases)
    no_error_rewards = no_syntax_error_reward(completions)

    return [f + e + s for f, e, s in zip(code_format_rewards, execution_rewards, no_error_rewards)]

# ==================== 辅助函数 ====================

def extract_answer(text: str) -> str:
    """从 <answer> 标签中提取内容。"""
    return extract_xml_tag(text, 'answer')

def extract_xml_tag(text: str, tag: str) -> str:
    """通用的 XML 标签提取。"""
    pattern = f'<{tag}>(.*?)</{tag}>'
    match = re.search(pattern, text, re.DOTALL)
    return match.group(1).strip() if match else ""

def extract_code_block(text: str) -> str:
    """从 markdown 代码块中提取代码。"""
    pattern = r'```(?:python)?\n(.*?)\n```'
    match = re.search(pattern, text, re.DOTALL)
    return match.group(1) if match else ""

def run_test_cases(code: str, test_cases: List[tuple]) -> bool:
    """
    使用测试用例执行代码（生产环境中必须使用沙箱！）。

    参数：
        code: Python 代码字符串
        test_cases: (输入, 期望输出) 元组列表

    返回：
        所有测试通过则返回 True
    """
    # 警告：这是一个简化示例
    # 在生产环境中，请使用适当的沙箱（如 docker、pypy sandbox）
    try:
        exec_globals = {}
        exec(code, exec_globals)

        for input_val, expected in test_cases:
            result = exec_globals['solution'](input_val)
            if result != expected:
                return False
        return True
    except:
        return False

# ==================== 奖励函数预设 ====================

# 数学/推理任务预设
MATH_REASONING_REWARDS = [
    incremental_format_reward,
    soft_xml_format_reward,
    exact_match_reward,
    reasoning_quality_reward,
]

# 代码生成预设
CODE_GENERATION_REWARDS = [
    code_block_format_reward,
    code_execution_reward,
    no_syntax_error_reward,
]

# 摘要任务预设
SUMMARIZATION_REWARDS = [
    ideal_length_reward,
    fuzzy_match_reward,
    no_repetition_penalty,
]

# 问答预设
QA_REWARDS = [
    exact_match_reward,
    min_length_reward,
    citation_reward,
]
