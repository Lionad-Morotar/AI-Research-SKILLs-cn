# CrewAI Flows 指南

## 概述

Flows 提供事件驱动的编排，可精确控制执行路径、状态管理和条件分支。当需要比 Crews 更多的控制时，请使用 Flows。

## 何时使用 Flows vs Crews

| 场景 | 使用 Crews | 使用 Flows |
|----------|-----------|-----------|
| 简单的多智能体协作 | ✅ | |
| 顺序/分层任务 | ✅ | |
| 条件分支 | | ✅ |
| 复杂状态管理 | | ✅ |
| 事件驱动工作流 | | ✅ |
| 混合（Crews 在 Flow 步骤中） | | ✅ |

## Flow 基础

### 创建 Flow

```python
from crewai.flow.flow import Flow, listen, start, router, or_, and_
from pydantic import BaseModel

# 定义状态模型
class MyState(BaseModel):
    counter: int = 0
    data: str = ""
    results: list = []

# 创建带类型状态的 flow
class MyFlow(Flow[MyState]):

    @start()
    def initialize(self):
        """入口点 - 最先运行"""
        self.state.counter = 1
        return {"initialized": True}

    @listen(initialize)
    def process(self, data):
        """在 initialize 完成后运行"""
        self.state.counter += 1
        return f"已处理: {data}"

# 运行 flow
flow = MyFlow()
result = flow.kickoff()
print(flow.state.counter)  # 访问最终状态
```

### Flow 装饰器

#### @start() - 入口点

```python
@start()
def begin(self):
    """最先执行的方法"""
    return {"status": "started"}

# 多个起点（并行运行）
@start()
def start_a(self):
    return "A"

@start()
def start_b(self):
    return "B"
```

#### @listen() - 事件触发器

```python
# 监听单个方法
@listen(initialize)
def after_init(self, result):
    """当 initialize 完成时运行"""
    return process(result)

# 监听字符串名称
@listen("high_confidence")
def handle_high(self):
    """当路由器返回 'high_confidence' 时运行"""
    pass
```

#### @router() - 条件分支

```python
@router(analyze)
def decide_path(self):
    """返回字符串以路由到特定监听器"""
    if self.state.confidence > 0.8:
        return "high_confidence"
    elif self.state.confidence > 0.5:
        return "medium_confidence"
    return "low_confidence"

@listen("high_confidence")
def handle_high(self):
    pass

@listen("medium_confidence")
def handle_medium(self):
    pass

@listen("low_confidence")
def handle_low(self):
    pass
```

#### or_() 和 and_() - 条件组合

```python
from crewai.flow.flow import or_, and_

# 当任一条件满足时触发
@listen(or_("success", "partial_success"))
def handle_any_success(self):
    pass

# 当两个条件都满足时触发
@listen(and_(task_a, task_b))
def after_both_complete(self):
    pass
```

## 状态管理

### Pydantic 状态模型

```python
from pydantic import BaseModel, Field
from typing import Optional

class WorkflowState(BaseModel):
    # 必需字段
    input_data: str

    # 带默认值的可选字段
    processed: bool = False
    confidence: float = 0.0
    results: list = Field(default_factory=list)
    error: Optional[str] = None

    # 嵌套模型
    metadata: dict = Field(default_factory=dict)

class MyFlow(Flow[WorkflowState]):
    @start()
    def init(self):
        # 访问状态
        print(self.state.input_data)

        # 修改状态
        self.state.processed = True
        self.state.results.append("item")
        self.state.metadata["timestamp"] = "2025-01-01"
```

### 状态初始化

```python
# 使用输入初始化
flow = MyFlow()
result = flow.kickoff(inputs={"input_data": "my data"})

# 或在 kickoff 前设置状态
flow.state.input_data = "my data"
result = flow.kickoff()
```

## 在 Flows 中集成 Crews

### Crew 作为 Flow 步骤

```python
from crewai import Crew, Agent, Task, Process
from crewai.flow.flow import Flow, listen, start

class ResearchFlow(Flow[ResearchState]):

    @start()
    def gather_requirements(self):
        return {"topic": self.state.topic}

    @listen(gather_requirements)
    def run_research_crew(self, requirements):
        # 定义 crew
        researcher = Agent(
            role="Researcher",
            goal="Research {topic}",
            backstory="Expert researcher"
        )

        research_task = Task(
            description="Research {topic} thoroughly",
            expected_output="Detailed findings",
            agent=researcher
        )

        crew = Crew(
            agents=[researcher],
            tasks=[research_task],
            process=Process.sequential
        )

        # 在 flow 中执行 crew
        result = crew.kickoff(inputs=requirements)
        self.state.research_output = result.raw
        return result

    @listen(run_research_crew)
    def process_results(self, crew_result):
        # 处理 crew 输出
        return {"summary": self.state.research_output[:500]}
```

### Flow 中的多个 Crews

```python
class MultiCrewFlow(Flow[MultiState]):

    @start()
    def init(self):
        return {"ready": True}

    @listen(init)
    def research_phase(self, data):
        return research_crew.kickoff(inputs={"topic": self.state.topic})

    @listen(research_phase)
    def writing_phase(self, research):
        return writing_crew.kickoff(inputs={"research": research.raw})

    @listen(writing_phase)
    def review_phase(self, draft):
        return review_crew.kickoff(inputs={"draft": draft.raw})
```

## 复杂 Flow 模式

### 并行执行

```python
class ParallelFlow(Flow[ParallelState]):

    @start()
    def init(self):
        return {"ready": True}

    # 这些在 init 之后并行运行
    @listen(init)
    def branch_a(self, data):
        return crew_a.kickoff()

    @listen(init)
    def branch_b(self, data):
        return crew_b.kickoff()

    @listen(init)
    def branch_c(self, data):
        return crew_c.kickoff()

    # 等待所有分支
    @listen(and_(branch_a, branch_b, branch_c))
    def merge_results(self):
        return {
            "a": self.state.result_a,
            "b": self.state.result_b,
            "c": self.state.result_c
        }
```

### 错误处理

```python
class RobustFlow(Flow[RobustState]):

    @start()
    def risky_operation(self):
        try:
            result = perform_operation()
            self.state.success = True
            return result
        except Exception as e:
            self.state.error = str(e)
            self.state.success = False
            return {"error": str(e)}

    @router(risky_operation)
    def handle_result(self):
        if self.state.success:
            return "success"
        return "failure"

    @listen("success")
    def continue_flow(self):
        pass

    @listen("failure")
    def handle_error(self):
        # 重试、告警或优雅降级
        pass
```

### 循环和重试

```python
class RetryFlow(Flow[RetryState]):

    @start()
    def attempt_task(self):
        result = try_operation()
        self.state.attempts += 1
        self.state.last_result = result
        return result

    @router(attempt_task)
    def check_result(self):
        if self.state.last_result.get("success"):
            return "success"
        if self.state.attempts >= 3:
            return "max_retries"
        return "retry"

    @listen("retry")
    def retry_task(self):
        # 递归调用 start
        return self.attempt_task()

    @listen("success")
    def finish(self):
        return {"completed": True}

    @listen("max_retries")
    def fail(self):
        return {"error": "超过最大重试次数"}
```

## Flow 可视化

```bash
# 创建 flow 项目
crewai create flow my_flow
cd my_flow

# 绘制 flow 图
crewai flow plot
```

这会生成 flow 执行路径的可视化表示。

## 最佳实践

1. **使用类型化状态** - Pydantic 模型可及早捕获错误
2. **保持方法专注** - 每个方法单一职责
3. **清晰的路由逻辑** - 路由器决策应简单明了
4. **处理错误** - 添加错误路径以增强健壮性
5. **增量测试** - 独立测试每条路径
6. **使用日志** - 添加详细输出用于调试
7. **小心管理状态** - 不要以意外的方式修改状态

## 常见模式

### 数据管道

```python
class DataPipeline(Flow[PipelineState]):
    @start()
    def extract(self):
        return extract_data()

    @listen(extract)
    def transform(self, data):
        return transform_data(data)

    @listen(transform)
    def load(self, data):
        return load_data(data)
```

### 审批工作流

```python
class ApprovalFlow(Flow[ApprovalState]):
    @start()
    def create_request(self):
        return create_request()

    @listen(create_request)
    def review(self, request):
        return review_crew.kickoff(inputs=request)

    @router(review)
    def approval_decision(self):
        if self.state.approved:
            return "approved"
        return "rejected"

    @listen("approved")
    def execute(self):
        return execute_request()

    @listen("rejected")
    def notify_rejection(self):
        return send_notification()
```

### 多阶段分析

```python
class AnalysisFlow(Flow[AnalysisState]):
    @start()
    def collect_data(self):
        return data_collection_crew.kickoff()

    @listen(collect_data)
    def analyze(self, data):
        return analysis_crew.kickoff(inputs={"data": data})

    @router(analyze)
    def quality_check(self):
        if self.state.confidence > 0.8:
            return "high_quality"
        return "needs_review"

    @listen("high_quality")
    def generate_report(self):
        return report_crew.kickoff()

    @listen("needs_review")
    def request_human_review(self):
        self.state.needs_human = True
        return "等待人工审核"
```
