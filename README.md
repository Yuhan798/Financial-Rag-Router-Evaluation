# Financial RAG Router Eval

一个用于评测金融 RAG 系统中 **LLM Router 意图识别与检索路由能力** 的轻量级多模型评测工具。

本项目面向证券、基金、期货、商品、保险、公告、财报、舆情等金融问答场景，通过调用多个 OpenAI-compatible 大模型接口，判断模型是否能将用户 Query 正确解析为结构化 JSON，并进一步评估其意图识别、实体抽取、指标识别、时效判断、风险等级判断和检索库路由效果。

## 1. 项目特点

- 支持多模型批量评测
- 支持 OpenAI-compatible API 调用
- 支持通过 `model_config.yaml` 统一管理模型配置
- 支持通过 `.env` 读取 API Key，避免密钥写入代码
- 支持标准化 Router JSON 输出 Schema
- 支持 JSON 解析校验与 Pydantic Schema 校验
- 支持意图、实体、指标、时效性、风险等级、检索路由等多维度评分
- 支持数据库别名归一化，例如将“XX研报库”归一到“XX研报库”
- 支持输出明细结果和模型汇总结果 CSV
- 已拆分为模块化结构，便于后续扩展 Prompt、评分规则和模型调用逻辑

## 2. 项目结构

```text
.
├── router_eval.py                  # 主入口，保留 python router_eval.py 的运行方式
├── test_cases.json                 # 测试集：金融 Query 与 expected 标注
├── model_config.yaml               # 模型配置：base_url、模型名、API Key 环境变量名等
├── requirements.txt                # Python 依赖
├── .env.example                    # 环境变量示例
├── .gitignore                      # Git 忽略文件
├── results/                        # 运行后自动生成的评测结果目录
│   ├── detail_results.csv
│   └── summary_results.csv
└── src/
    └── router_eval/
        ├── __init__.py
        ├── constants.py            # 数据库、意图、实体类型、别名等常量
        ├── schemas.py              # Pydantic 输出 Schema
        ├── prompts.py              # SYSTEM_PROMPT 与用户 Prompt 构造
        ├── config_loader.py        # 模型配置和测试集读取
        ├── llm_client.py           # LLM API 调用逻辑
        ├── parser.py               # JSON 抽取与 Schema 校验
        ├── scoring.py              # 多维度评分逻辑
        └── runner.py               # 多模型批量评测主流程
```

## 3. 环境要求

建议使用 Python 3.9 及以上版本。

安装依赖：

```bash
pip install -r requirements.txt
```

当前依赖包括：

```text
openai
pydantic
pandas
pyyaml
python-dotenv
```

## 4. 配置方法

### 4.1 配置 API Key

复制 `.env.example` 为 `.env`：

```bash
cp .env.example .env
```

然后在 `.env` 中填写自己的 API Key：

```bash
QWEN_API_KEY=your_qwen_api_key
DEEPSEEK_API_KEY=your_deepseek_api_key
OPENAI_API_KEY=your_openai_api_key
```

注意：`.env` 包含敏感信息，不要上传到 GitHub。

### 4.2 配置模型

在 `model_config.yaml` 中配置需要评测的模型。示例：

```yaml
models:
  - name: qwen-plus
    provider: openai_compatible
    base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1"
    api_key_env: "QWEN_API_KEY"
    model: "qwen-plus"
    temperature: 0
    timeout: 60

  - name: deepseek-chat
    provider: openai_compatible
    base_url: "https://api.deepseek.com"
    api_key_env: "DEEPSEEK_API_KEY"
    model: "deepseek-chat"
    temperature: 0
    timeout: 60
```

字段说明：

| 字段 | 说明 |
|---|---|
| `name` | 模型在评测结果中的显示名称 |
| `provider` | 模型供应商类型，目前用于标识 OpenAI-compatible 接口 |
| `base_url` | 模型服务的 API Base URL |
| `api_key_env` | `.env` 中对应的 API Key 环境变量名 |
| `model` | 实际调用的模型名称 |
| `temperature` | 采样温度，评测场景建议设置为 0 |
| `timeout` | 单次请求超时时间，单位为秒 |

## 5. 运行方式

默认运行：

```bash
python router_eval.py
```

指定配置文件、测试集和输出目录：

```bash
python router_eval.py \
  --config model_config.yaml \
  --test test_cases.json \
  --output results
```

查看命令行参数：

```bash
python router_eval.py --help
```

## 6. 测试集格式

测试样例存放在 `test_cases.json` 中，每条样例包含：

- `id`：测试用例编号
- `query`：真实用户金融问题
- `query_context_date`：评测上下文日期
- `expected`：人工标注的期望结果

示例：

```json
{
  "id": "TC001",
  "query": "铜陵有色 000630 今日开盘价 2026年4月10日",
  "query_context_date": "2026-04-10",
  "expected": {
    "intent": {
      "primary": "stock_quote",
      "sub": [],
      "acceptable": ["stock_market_data"]
    },
    "entities": [
      {
        "name": "铜陵有色",
        "code": "000630",
        "type": "stock",
        "required": true
      }
    ],
    "metrics": ["开盘价"],
    "freshness": "realtime",
    "risk_level": "low",
    "routes": [
      {
        "database": "实时行情库",
        "role": "primary",
        "required": true,
        "priority": 1,
        "retrieval_methods": ["api", "structured_query"],
        "weight": 0.85
      }
    ]
  }
}
```

## 7. Router 输出格式

模型需要严格输出 JSON，不要输出 Markdown、解释文字或代码块。

目标输出格式如下：

```json
{
  "primary_intent": "",
  "sub_intents": [],
  "entities": [
    {
      "name": "",
      "code": "",
      "type": ""
    }
  ],
  "time_range": "",
  "metrics": [],
  "answer_type": "",
  "freshness": "",
  "risk_level": "",
  "retrieval_plan": [
    {
      "database": "",
      "priority": 1,
      "retrieval_method": "",
      "reason": ""
    }
  ],
  "query_rewrites": [],
  "confidence": 0.0
}
```

## 8. 评分维度

项目会对每条测试样例计算多个维度的分数：

| 维度 | 说明 |
|---|---|
| `intent_score` | 主意图和子意图是否正确 |
| `entity_score` | 实体名称、代码和实体类型是否命中 |
| `metric_score` | 用户关注指标是否识别正确 |
| `route_selection_score` | 检索库选择是否覆盖 expected routes |
| `required_route_recall` | 必选检索库召回率 |
| `route_precision` | 输出检索库中有多少属于 expected routes |
| `priority_score` | 检索库优先级是否正确 |
| `retrieval_method_score` | 检索方式是否符合预期 |
| `freshness_score` | 时效类型是否正确 |
| `risk_confidence_score` | 风险等级和 confidence 是否合理 |
| `overall_score` | 综合得分 |

当前综合得分权重如下：

```text
overall_score =
  0.10 * base_score
+ 0.15 * intent_score
+ 0.20 * entity_score
+ 0.30 * route_selection_score
+ 0.10 * priority_score
+ 0.05 * retrieval_method_score
+ 0.05 * freshness_score
+ 0.03 * metric_score
+ 0.02 * risk_confidence_score
```

其中，`route_selection_score` 权重最高，因为本项目核心目标是评估金融 RAG Router 的检索路由能力。

## 9. 输出结果

运行结束后，会在 `results/` 目录下生成两个文件：

```text
results/
├── detail_results.csv
└── summary_results.csv
```

### detail_results.csv

每个模型在每条测试样例上的详细结果，包括：

- 原始 Query
- 模型原始输出
- JSON 是否解析成功
- Schema 是否校验通过
- 预测意图、实体、数据库路由
- 各项评分
- 请求耗时
- 错误信息

### summary_results.csv

每个模型的汇总表现，包括：

- 测试样例数
- JSON 解析成功率
- Schema 通过率
- 平均总分
- 平均延迟
- 各评分维度平均分

## 10. 模块说明

| 模块 | 作用 |
|---|---|
| `constants.py` | 集中管理数据库枚举、意图枚举、别名映射和风险等级顺序 |
| `schemas.py` | 定义 LLM Router 输出的 Pydantic Schema |
| `prompts.py` | 管理系统 Prompt 和用户 Prompt 模板 |
| `config_loader.py` | 读取模型配置和测试集 |
| `llm_client.py` | 调用 OpenAI-compatible LLM 接口 |
| `parser.py` | 从模型输出中抽取 JSON 并校验 Schema |
| `scoring.py` | 计算意图、实体、指标、路由、优先级、风险等评分 |
| `runner.py` | 串联加载、调用、解析、评分和结果保存流程 |

## 11. GitHub 提交建议

建议提交：

```text
README.md
router_eval.py
requirements.txt
model_config.yaml
test_cases.json
.env.example
.gitignore
src/router_eval/*.py
```

不要提交：

```text
.env
results/
__pycache__/
*.pyc
```

## 12. 后续可扩展方向

- 增加更多金融场景测试样例
- 支持只评测指定模型或指定 case type
- 支持并发调用多个模型，提高评测速度
- 支持将评分结果输出为 Excel 或可视化报告
- 支持 Prompt A/B Test
- 支持按行业、资产类型、风险等级拆分统计模型表现
