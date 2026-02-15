# 生产部署指南

在生产环境中部署 SGLang 的完整指南。

## 服务器部署

### 基本服务器

```bash
python -m sglang.launch_server \
    --model-path meta-llama/Meta-Llama-3-8B-Instruct \
    --host 0.0.0.0 \
    --port 30000 \
    --mem-fraction-static 0.9
```

### 多 GPU（张量并行）

```bash
# 在 4 个 GPU 上运行 Llama 3-70B
python -m sglang.launch_server \
    --model-path meta-llama/Meta-Llama-3-70B-Instruct \
    --tp 4 \
    --port 30000
```

### 量化

```bash
# FP8 量化（H100）
python -m sglang.launch_server \
    --model-path meta-llama/Meta-Llama-3-70B-Instruct \
    --quantization fp8 \
    --tp 4

# INT4 AWQ 量化
python -m sglang.launch_server \
    --model-path TheBloke/Llama-2-70B-AWQ \
    --quantization awq \
    --tp 2

# INT4 GPTQ 量化
python -m sglang.launch_server \
    --model-path TheBloke/Llama-2-70B-GPTQ \
    --quantization gptq \
    --tp 2
```

## Docker 部署

### Dockerfile

```dockerfile
FROM nvidia/cuda:12.1.0-devel-ubuntu22.04

# 安装 Python
RUN apt-get update && apt-get install -y python3.10 python3-pip git

# 安装 SGLang
RUN pip3 install "sglang[all]" flashinfer -i https://flashinfer.ai/whl/cu121/torch2.4/

# 复制模型（或在运行时下载）
WORKDIR /app

# 暴露端口
EXPOSE 30000

# 启动服务器
CMD ["python3", "-m", "sglang.launch_server", \
     "--model-path", "meta-llama/Meta-Llama-3-8B-Instruct", \
     "--host", "0.0.0.0", \
     "--port", "30000"]
```

### 构建和运行

```bash
# 构建镜像
docker build -t sglang:latest .

# 使用 GPU 运行
docker run --gpus all -p 30000:30000 sglang:latest

# 使用特定 GPU 运行
docker run --gpus '"device=0,1,2,3"' -p 30000:30000 sglang:latest

# 使用自定义模型运行
docker run --gpus all -p 30000:30000 \
    -e MODEL_PATH="meta-llama/Meta-Llama-3-70B-Instruct" \
    -e TP_SIZE="4" \
    sglang:latest
```

## Kubernetes 部署

### Deployment YAML

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: sglang-llama3-70b
spec:
  replicas: 2
  selector:
    matchLabels:
      app: sglang
  template:
    metadata:
      labels:
        app: sglang
    spec:
      containers:
      - name: sglang
        image: sglang:latest
        command:
          - python3
          - -m
          - sglang.launch_server
          - --model-path=meta-llama/Meta-Llama-3-70B-Instruct
          - --tp=4
          - --host=0.0.0.0
          - --port=30000
          - --mem-fraction-static=0.9
        ports:
        - containerPort: 30000
          name: http
        resources:
          limits:
            nvidia.com/gpu: 4
        livenessProbe:
          httpGet:
            path: /health
            port: 30000
          initialDelaySeconds: 60
          periodSeconds: 10
        readinessProbe:
          httpGet:
            path: /health
            port: 30000
          initialDelaySeconds: 30
          periodSeconds: 5
---
apiVersion: v1
kind: Service
metadata:
  name: sglang-service
spec:
  selector:
    app: sglang
  ports:
  - port: 80
    targetPort: 30000
  type: LoadBalancer
```

## 监控

### 健康检查

```bash
# 健康端点
curl http://localhost:30000/health

# 模型信息
curl http://localhost:30000/v1/models

# 服务器统计
curl http://localhost:30000/stats
```

### Prometheus 指标

```bash
# 启动带指标的服务器
python -m sglang.launch_server \
    --model-path meta-llama/Meta-Llama-3-8B-Instruct \
    --enable-metrics

# 指标端点
curl http://localhost:30000/metrics

# 关键指标：
# - sglang_request_total
# - sglang_request_duration_seconds
# - sglang_tokens_generated_total
# - sglang_active_requests
# - sglang_queue_size
# - sglang_radix_cache_hit_rate
# - sglang_gpu_memory_used_bytes
```

### 日志

```bash
# 启用调试日志
python -m sglang.launch_server \
    --model-path meta-llama/Meta-Llama-3-8B-Instruct \
    --log-level debug

# 日志写入文件
python -m sglang.launch_server \
    --model-path meta-llama/Meta-Llama-3-8B-Instruct \
    --log-file /var/log/sglang.log
```

## 负载均衡

### NGINX 配置

```nginx
upstream sglang_backend {
    least_conn;  # 路由到最不繁忙的实例
    server sglang-1:30000 max_fails=3 fail_timeout=30s;
    server sglang-2:30000 max_fails=3 fail_timeout=30s;
    server sglang-3:30000 max_fails=3 fail_timeout=30s;
}

server {
    listen 80;

    location / {
        proxy_pass http://sglang_backend;
        proxy_http_version 1.1;
        proxy_set_header Connection "";
        proxy_read_timeout 300s;
        proxy_connect_timeout 10s;

        # 用于流式输出
        proxy_buffering off;
        proxy_cache off;
    }

    location /metrics {
        proxy_pass http://sglang_backend/metrics;
    }
}
```

## 自动扩缩容

### 基于 GPU 利用率的 HPA

```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: sglang-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: sglang-llama3-70b
  minReplicas: 2
  maxReplicas: 10
  metrics:
  - type: Pods
    pods:
      metric:
        name: nvidia_gpu_duty_cycle
      target:
        type: AverageValue
        averageValue: "80"  # GPU >80% 时扩容
```

### 基于活跃请求数的 HPA

```yaml
metrics:
- type: Pods
  pods:
    metric:
      name: sglang_active_requests
    target:
      type: AverageValue
      averageValue: "50"  # 每个 pod >50 活跃请求时扩容
```

## 性能调优

### 内存优化

```bash
# 减少内存使用
python -m sglang.launch_server \
    --model-path meta-llama/Meta-Llama-3-70B-Instruct \
    --tp 4 \
    --mem-fraction-static 0.85 \  # 使用 85% GPU 内存
    --max-radix-cache-len 8192    # 限制缓存为 8K token
```

### 吞吐量优化

```bash
# 最大化吞吐量
python -m sglang.launch_server \
    --model-path meta-llama/Meta-Llama-3-8B-Instruct \
    --mem-fraction-static 0.95 \  # 更多内存用于批处理
    --max-radix-cache-len 16384 \ # 更大的缓存
    --max-running-requests 256    # 更多并发请求
```

### 延迟优化

```bash
# 最小化延迟
python -m sglang.launch_server \
    --model-path meta-llama/Meta-Llama-3-8B-Instruct \
    --max-running-requests 32 \   # 更少并发（减少排队）
    --schedule-policy fcfs         # 先来先服务
```

## 多节点部署

### Ray 集群设置

```bash
# 主节点
ray start --head --port=6379

# 工作节点
ray start --address='head-node:6379'

# 跨集群启动服务器
python -m sglang.launch_server \
    --model-path meta-llama/Meta-Llama-3-405B-Instruct \
    --tp 8 \
    --num-nodes 2  # 使用 2 个节点（各 8 GPU）
```

## 安全

### API 认证

```bash
# 使用 API 密钥启动
python -m sglang.launch_server \
    --model-path meta-llama/Meta-Llama-3-8B-Instruct \
    --api-key YOUR_SECRET_KEY

# 客户端请求
curl http://localhost:30000/v1/chat/completions \
  -H "Authorization: Bearer YOUR_SECRET_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "default", "messages": [...]}'
```

### 网络策略（Kubernetes）

```yaml
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: sglang-policy
spec:
  podSelector:
    matchLabels:
      app: sglang
  policyTypes:
  - Ingress
  ingress:
  - from:
    - podSelector:
        matchLabels:
          app: api-gateway  # 只允许来自网关的请求
    ports:
    - protocol: TCP
      port: 30000
```

## 故障排除

### 内存使用过高

**检查**：
```bash
nvidia-smi
curl http://localhost:30000/stats | grep cache
```

**解决方案**：
```bash
# 减少缓存大小
--max-radix-cache-len 4096

# 减少内存比例
--mem-fraction-static 0.75

# 启用量化
--quantization fp8
```

### 吞吐量低

**检查**：
```bash
curl http://localhost:30000/stats | grep queue_size
```

**解决方案**：
```bash
# 增加批大小
--max-running-requests 256

# 添加更多 GPU
--tp 4  # 增加张量并行度

# 检查缓存命中率（应 >70%）
curl http://localhost:30000/stats | grep cache_hit_rate
```

### 延迟高

**检查**：
```bash
curl http://localhost:30000/metrics | grep duration
```

**解决方案**：
```bash
# 减少并发请求数
--max-running-requests 32

# 使用 FCFS 调度（无批处理延迟）
--schedule-policy fcfs

# 添加更多副本（水平扩展）
```

### OOM 错误

**解决方案**：
```bash
# 减少批大小
--max-running-requests 128

# 减少缓存
--max-radix-cache-len 2048

# 启用量化
--quantization awq

# 增加张量并行度
--tp 8
```

## 最佳实践

1. **使用 RadixAttention** - 默认启用，对智能体有 5-10 倍加速
2. **监控缓存命中率** - 智能体/少样本工作流目标 >70%
3. **设置健康检查** - 使用 `/health` 端点用于 k8s 探针
4. **启用指标** - 使用 Prometheus + Grafana 监控
5. **使用负载均衡** - 在副本间分配负载
6. **调优内存** - 从 `--mem-fraction-static 0.9` 开始，根据 OOM 调整
7. **使用量化** - H100 用 FP8，A100 用 AWQ/GPTQ
8. **设置自动扩缩容** - 基于 GPU 利用率或活跃请求数扩容
9. **日志持久化** - 使用 `--log-file` 用于调试
10. **生产前测试** - 使用预期流量模式运行负载测试

## 成本优化

### GPU 选择

**A100 80GB**（$3-4/小时）：
- Llama 3-70B 配合 FP8（TP=4）
- 吞吐量：10,000-15,000 tok/s
- 每 1M token 成本：$0.20-0.30

**H100 80GB**（$6-8/小时）：
- Llama 3-70B 配合 FP8（TP=4）
- 吞吐量：20,000-30,000 tok/s
- 每 1M token 成本：$0.15-0.25（快 2 倍）

**L4**（$0.50-1/小时）：
- Llama 3-8B
- 吞吐量：1,500-2,500 tok/s
- 每 1M token 成本：$0.20-0.40

### 批处理以提高成本效率

**低批次（batch=1）**：
- 吞吐量：1,000 tok/s
- 成本：$3/小时 ÷ 1M tok/小时 = $3/M tokens

**高批次（batch=128）**：
- 吞吐量：8,000 tok/s
- 成本：$3/小时 ÷ 8M tok/小时 = $0.375/M tokens
- **8 倍成本降低**

**推荐**：目标批大小 64-256 以获得最佳成本/延迟比。
