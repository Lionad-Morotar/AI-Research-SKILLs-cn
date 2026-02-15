# AutoGPT 故障排除指南

## 安装问题

### Docker compose 失败

**错误**：`Cannot connect to the Docker daemon`

**修复**：
```bash
# 启动 Docker 守护进程
sudo systemctl start docker

# 或在 macOS 上
open -a Docker

# 验证 Docker 正在运行
docker ps
```

**错误**：`Port already in use`

**修复**：
```bash
# 查找占用端口的进程
lsof -i :8006

# 终止进程
kill -9 <PID>

# 或在 docker-compose.yml 中更改端口
```

### 数据库迁移失败

**错误**：`Migration failed: relation already exists`

**修复**：
```bash
# 重置数据库
docker compose down -v
docker compose up -d db

# 重新运行迁移
cd backend
poetry run prisma migrate reset --force
poetry run prisma migrate deploy
```

**错误**：`Connection refused to database`

**修复**：
```bash
# 检查数据库是否运行
docker compose ps db

# 检查数据库日志
docker compose logs db

# 验证 .env 中的 DATABASE_URL
echo $DATABASE_URL
```

### 前端构建失败

**错误**：`Module not found: Can't resolve '@/components/...'`

**修复**：
```bash
# 清除 node modules 并重新安装
rm -rf node_modules
rm -rf .next
npm install

# 或使用 pnpm
pnpm install --force
```

**错误**：`Supabase client not initialized`

**修复**：
```bash
# 验证环境变量
cat .env | grep SUPABASE

# 必需的变量：
# NEXT_PUBLIC_SUPABASE_URL=http://localhost:8000
# NEXT_PUBLIC_SUPABASE_ANON_KEY=your-key
```

## 服务问题

### 后端服务无法启动

**错误**：`rest_server exited with code 1`

**诊断**：
```bash
# 检查日志
docker compose logs rest_server

# 常见问题：
# - 缺少环境变量
# - 数据库连接失败
# - Redis 连接失败
```

**修复**：
```bash
# 验证所有依赖服务正在运行
docker compose ps

# 按顺序重启服务
docker compose restart db redis rabbitmq
sleep 10
docker compose restart rest_server executor
```

### 执行器未处理任务

**错误**：任务卡在 QUEUED 状态

**诊断**：
```bash
# 检查执行器日志
docker compose logs executor

# 检查 RabbitMQ 队列
# 访问 http://localhost:15672 (guest/guest)
# 查看队列深度
```

**修复**：
```bash
# 重启执行器
docker compose restart executor

# 如果队列积压，扩展执行器
docker compose up -d --scale executor=3
```

### WebSocket 连接失败

**错误**：`WebSocket connection to 'ws://localhost:8001/ws' failed`

**修复**：
```bash
# 检查 WebSocket 服务器是否运行
docker compose logs websocket_server

# 验证端口可访问
nc -zv localhost 8001

# 检查防火墙规则
sudo ufw allow 8001
```

## 智能体执行问题

### 智能体卡在运行状态

**诊断**：
```bash
# 通过 API 检查执行状态
curl http://localhost:8006/api/v1/executions/{execution_id}

# 检查节点执行日志
docker compose logs executor | grep {execution_id}
```

**修复**：
```python
# 通过 API 取消卡住的执行
import requests

response = requests.post(
    f"http://localhost:8006/api/v1/executions/{execution_id}/cancel",
    headers={"Authorization": f"Bearer {token}"}
)
```

### LLM block 超时

**错误**：`TimeoutError: LLM call exceeded timeout`

**修复**：
```python
# 在 block 配置中增加超时
{
    "block_id": "llm-block",
    "config": {
        "timeout_seconds": 120,  # 从默认 60 增加
        "max_retries": 3
    }
}
```

### 凭证错误

**错误**：`CredentialsNotFoundError: No credentials for provider openai`

**修复**：
1. 导航到 Profile > Integrations
2. 添加 OpenAI API key
3. 确保图具有凭证映射

```json
{
    "credential_mapping": {
        "openai": "user_credential_id"
    }
}
```

### 执行期间内存问题

**错误**：`MemoryError` 或容器被终止 (OOMKilled)

**修复**：
```yaml
# 在 docker-compose.yml 中增加内存限制
executor:
    deploy:
        resources:
            limits:
                memory: 4G
            reservations:
                memory: 2G
```

## 图/Block 问题

### Block 未出现在 UI 中

**诊断**：
```python
# 检查 block 注册
from backend.data.block import get_all_blocks

blocks = get_all_blocks()
print([b.name for b in blocks])
```

**修复**：
```python
# 确保 block 在 __init__.py 中导入
# backend/blocks/__init__.py
from backend.blocks.my_block import MyBlock

BLOCKS = [
    MyBlock,
    # ...
]
```

### 图保存失败

**错误**：`GraphValidationError: Invalid link configuration`

**诊断**：
```python
# 验证图结构
from backend.data.graph import validate_graph

errors = validate_graph(graph_data)
print(errors)
```

**修复**：
- 确保所有链接连接有效节点
- 检查输入/输出名称匹配
- 验证必需输入已连接

### 检测到循环依赖

**错误**：`GraphValidationError: Circular dependency in graph`

**修复**：
```python
# 查找循环
import networkx as nx

G = nx.DiGraph()
for link in graph.links:
    G.add_edge(link.source_id, link.sink_id)

cycles = list(nx.simple_cycles(G))
print(f"发现循环: {cycles}")
```

## 性能问题

### 图执行缓慢

**诊断**：
```python
# 分析执行
import cProfile

profiler = cProfile.Profile()
profiler.enable()
await executor.execute_graph(graph_id, inputs)
profiler.disable()
profiler.print_stats(sort='cumulative')
```

**修复**：
- 并行化独立节点
- 减少不必要的 API 调用
- 缓存重复计算

### 数据库查询延迟高

**诊断**：
```bash
# 在 PostgreSQL 中启用查询日志
docker exec -it autogpt-db psql -U postgres
\x
SHOW log_min_duration_statement;
SET log_min_duration_statement = 100;  -- 记录 > 100ms 的查询
```

**修复**：
```sql
-- 添加缺失的索引
CREATE INDEX CONCURRENTLY idx_executions_user_created
ON "AgentGraphExecution" ("userId", "createdAt" DESC);

ANALYZE "AgentGraphExecution";
```

### Redis 内存增长

**诊断**：
```bash
# 检查 Redis 内存使用
docker exec -it autogpt-redis redis-cli INFO memory

# 检查键数量
docker exec -it autogpt-redis redis-cli DBSIZE
```

**修复**：
```bash
# 清除过期键
docker exec -it autogpt-redis redis-cli --scan --pattern "exec:*" | head -1000 | xargs docker exec -i autogpt-redis redis-cli DEL

# 设置内存策略
docker exec -it autogpt-redis redis-cli CONFIG SET maxmemory-policy volatile-lru
```

## 调试技巧

### 启用调试日志

```bash
# 在 .env 中设置
LOG_LEVEL=DEBUG

# 或针对特定模块
LOG_LEVEL_EXECUTOR=DEBUG
LOG_LEVEL_BLOCKS=DEBUG
```

### 追踪执行流程

```python
import logging

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger("backend.executor")

# 添加到执行器
logger.debug(f"正在执行节点 {node_id}，输入: {inputs}")
```

### 单独测试 block

```python
import asyncio
from backend.blocks.my_block import MyBlock

async def test_block():
    block = MyBlock()
    inputs = {"query": "test"}

    async for output_name, value in block.execute(inputs):
        print(f"{output_name}: {value}")

asyncio.run(test_block())
```

### 检查消息队列

```bash
# RabbitMQ 管理 UI
# http://localhost:15672 (guest/guest)

# 通过 CLI 列出队列
docker exec autogpt-rabbitmq rabbitmqctl list_queues name messages consumers

# 清除队列
docker exec autogpt-rabbitmq rabbitmqctl purge_queue graph-execution
```

## 获取帮助

1. **文档**：https://docs.agpt.co
2. **GitHub Issues**：https://github.com/Significant-Gravitas/AutoGPT/issues
3. **Discord**：https://discord.gg/autogpt

### 报告问题

请包含：
- AutoGPT 版本：`git describe --tags`
- Docker 版本：`docker --version`
- 错误日志：`docker compose logs > logs.txt`
- 复现步骤
- 图配置（脱敏后）
- 环境：操作系统、硬件规格
