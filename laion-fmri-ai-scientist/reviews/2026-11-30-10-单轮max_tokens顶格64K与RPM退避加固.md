# 审查说明 · 第 10 轮：单轮 `max_tokens` 顶格上调至 64K（`65536`）与 3-RPM 限流退避加固

> 用途：交给独立评审方（不同模型族）复核。只需判定本列断言真假、找出会导致静默错误的薄弱点、否掉错误的执行顺序；不需要重写架构。
> 项目：LAION-fMRI 单篇论文全自动复现 Agent（`kimi-k3.1-pro` 规划/编码/图表巡检 + `deepseek-reasoner` 异构规划/终审评审，Bubblewrap/Docker 无网沙箱执行）。
> 本轮范围：按用户指令将单轮 `max_tokens` 顶格调至两端安全上限 `65536`（配合已落地的 `paper_excerpt` 45K 字符摘录与 HTTP 400 `max_tokens` 自动折半降档），并将 `HTTP 429` 退避升级为 `Retry-After` / `15*(attempt+1)` 秒以兼容 Kimi 账号 `3 RPM` 限流；未改 `primitives.py`、`prompts/`。

## 1. 变更清单

| 文件 | 变化（行数前后） | 净影响 |
|---|---|---|
| `llm.py` | 168 → 172（+4） | `complete()` 默认 `max_tokens` 升至 `65536`；请求超时由 `360s` 升至 `600s`；`HTTP 429` 优先读取数字型 `Retry-After` 头，否则按 `15, 30, 45` 秒（累计 90s）退避以穿过 60s 滑动窗口。 |
| `reproduce_agent.py` | 1272 → 1272（±0） | `Reproduction.model()` 单次 `max_tokens` 由 `min(32768, remaining)` 升至 `min(65536, remaining)`（同时继承 `paper_excerpt` 确定性摘录）。 |
| `test_primitives.py` | 1373 → 1402（+29） | 更新单次 `max_tokens == 65536` 断言；新增 `test_http_429_uses_rpm_safe_backoff_and_retry_after` 覆盖 `timeout == 600`、`15s` 默认限流退避与 `Retry-After` 响应头解析。 |

**本次最重要的设计取舍**：将单轮 `max_tokens` 顶格设为 `65536`（64K），同时保留 `llm.py` 中 `HTTP 400 ("max_tokens")` 自动折半降档（`65536 → 32768 → 16384`）兜底，使正常长推理拥有完整 64K 空间，而极端长上下文触及 DeepSeek 128K 总窗时仍可无损自动回退。

## 2. 我可证伪的断言（请逐条判定真/假）

| # | 断言 | 我给出的证据 |
|---|---|---|
| A1 | `kimi-k3.1-pro`（`api.moonshot.cn/v1`）与 `deepseek-reasoner`（`api.deepseek.com/v1`）对 `max_tokens=65536` 均返回 `HTTP 200 OK`。 | 本地直连两端 `/chat/completions` 实测：`KIMI 65536 -> HTTP 200 stop`、`DEEPSEEK 65536 -> HTTP 200 stop`。 |
| A2 | 若某轮历史消息极长导致 `prompt_tokens + 65536` 超出远端总上下文窗口并返回含 `max_tokens` 的 `HTTP 400`，`LLMClient._request` 会自动折半重试而不会直接中断。 | 见第 3 节 `llm.py` 内联实现与 `test_max_tokens_downshift_on_provider_400` 实测通过。 |
| A3 | 当前 Kimi 组织配额存在 `RPM = 3` 限制时，旧 `1+2+4=7s` 退避无法跨过 20s~60s 限流窗，而新 `15+30+45=90s`（或 `Retry-After`）可覆盖完整 1 分钟滑动窗口。 | 接口实测第四次连续探测返回 `HTTP 429 ... RPM rate limit, limit: 3`；`test_http_429_uses_rpm_safe_backoff_and_retry_after` 验证 `slept == [15, 22]`。 |

**一旦错后果最重的断言**：**A2、A3**（若长历史轮次报 HTTP 400 且错误正文不含 `max_tokens` 字样则不会触发折半；若 `execute` 快速工具轮触发 429 退避不足会直接终止整场实验）。

## 3. 关键实现（评审方看不到仓库，故内联）

```python
# llm.py (lines 130-166)
        for attempt in range(4):
            delay = 2 ** attempt
            request = Request(self.endpoint, _json(payload).encode("utf-8"), method="POST",
                              headers={"Content-Type": "application/json"})
            request.add_unredirected_header("Authorization", f"Bearer {self._api_key}")
            try:
                with urlopen(request, timeout=600) as response:
                    raw = response.read().decode("utf-8", errors="replace")
            except HTTPError as exc:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                with exc:
                    raw = exc.read().decode("utf-8", errors="replace")
                self._log_response(directory, attempt, raw)
                if exc.code == 400 and "max_tokens" in raw.lower() and attempt < 3:
                    current = int(payload.get("max_tokens") or 0)
                    if current > 1024:
                        payload["max_tokens"] = max(1024, current // 2)
                        continue
                retryable = exc.code == 429 or 500 <= exc.code <= 599
                if not retryable or attempt == 3:
                    raise LLMError(f"Provider returned HTTP {exc.code}; log: {directory}") from None
                if exc.code == 429:
                    delay = int(retry_after) if retry_after and retry_after.isdigit() else 15 * (attempt + 1)
            except (OSError, URLError, TimeoutError):
                if attempt == 3:
                    raise LLMError(f"Provider request failed after retries; log: {directory}") from None
            else:
                self._log_response(directory, attempt, raw)
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        self.last_max_tokens = payload.get("max_tokens")
                        return parsed
                except ValueError:
                    pass
                raise LLMError(f"Provider returned invalid JSON; log: {directory}") from None
            time.sleep(delay)
```

```python
# reproduce_agent.py (lines 593-602)
    def model(self, client: LLMClient, messages: list[dict], *, json_output=False, tools=None):
        used = self.kimi.total_tokens + self.reviewer.total_tokens
        remaining = self.args.tokens - used
        if remaining < 512 or time.monotonic() - self.started >= self.args.seconds:
            raise RuntimeError("Run budget exhausted")
        return client.complete(
            messages, tools=tools, json_output=json_output, max_tokens=min(65536, remaining),
            input_hashes=self.inputs,
        )
```

## 4. 我已知的薄弱点（请重点攻击）

1. **HTTP 400 上下文超限识别目前仅匹配 `"max_tokens" in raw.lower()`**：部分兼容网关在 `prompt_tokens + max_tokens > context_length` 时报错文案写的是 `"maximum context length"` 而未出现 `"max_tokens"` 字面量，此时不会触发自动折半。
2. **429 退避耗时计入整场运行的 `--seconds` 墙钟预算**：若在 `execute()` 多次触发 `15s/30s` 限流等待，会消耗 `--seconds` 时间，因此实跑 CLI 宜给足 `--seconds 3600`。

## 5. 未解决、需要人决定的事项

1. **下一篇实测目标论文的选择**：当前系统已处于双端同步就绪态，等待用户指定下一篇视觉/认知神经科学目标论文直接上机复现。

## 6. 下一步规划（请先否掉错误顺序，再看细节）

1. **同步第 10 轮代码与审查记录至 `turing` 并完成远端全量单测**
   - 做什么：`rsync` 同步 `llm.py`、`reproduce_agent.py`、`test_primitives.py`、`reviews/` 到 `turing`，执行 `~/pytorch/bin/pytest -q` 并规范化文件名编码。
   - 为什么现在做：确保生产节点与本地完全一致且 `paper_excerpt` + `65536` + `429` 退避全部在 Python 3.10 下通过验证。
   - 验收判据：`turing` 输出 `46 passed`。
2. **接收新测试论文并执行端到端无人干预复现与实时节点监控**
   - 做什么：上传用户指定的新论文至 `turing:~/projects/pilot_inputs/`，以 `--tokens 5000000 --seconds 3600` 启动 `reproduce_agent.py`，逐节点监控日志直至产出终审报告。
   - 为什么现在做：验证完整系统在目标领域论文上的真实复现表现。
   - 验收判据：生成完整 `completion.done.json` 与 `report.md`，无截断或限流中断。

- **本轮明确不做的事**：不修改任何科学提示词或引入特定论文逻辑。
- **编排依赖**：步骤 1 → 步骤 2 串行。

## 7. 请评审方只做这几件事
1. 第 2 节断言逐条判定真/假/证据不足
2. 第 4 节薄弱点逐条判定是否导致静默错误
3. **第 6 节规划的顺序错误/遗漏/不该做的事（优先于 2、3）**
4. 文档与代码之间的不一致
5. 不要给"应该重构"类建议（本项目以少文件少步骤为约束）

## 8. 本轮验证结果

| 检查项 | 结果 |
|---|---|
| 本地 `pytest -q`（macOS `/Users/isa/Desktop/认知科学自动化/laion-fmri-ai-scientist`） | `44 passed in 4.16s` |
| 两端接口 `max_tokens=65536` 实测 | `KIMI 65536 -> HTTP 200 stop`, `DEEPSEEK 65536 -> HTTP 200 stop` |
