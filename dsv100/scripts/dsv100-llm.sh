#!/usr/bin/env bash
# dsv100-llm.sh —— 直连 gpu19:18000 的最小客户端
#
# 端点：vLLM 多机 PP4×TP4（--nnodes 2 --node-rank 0，master 172.31.0.1:29511）
# 模型：deepseek-v4.1-flash，max_model_len 16384，DSpark 投机 5 token
# 鉴权：无。服务未设 --api-key，Authorization 头可省略（这里仍发一个占位值）。
#
# 两个名义模型，同一个真实 id，区别只在 chat_template_kwargs.thinking：
#   deepseek-v4.1-flash           thinking=false   快，编码/改写用这个
#   deepseek-v4.1-flash-thinking  thinking=true    复杂推理用，默认 max_tokens 提到 1024
#
# 注意：服务端 default-chat-template-kwargs 是 {"thinking": true}。
# 通用 OpenAI 客户端如果不传这个字段，拿到的是 thinking=on，推理链在
# choices[0].message.reasoning_content 里，且同样占用 max_tokens。
#
# 依赖：curl、jq
#
# 用法：
#   scripts/dsv100-llm.sh "写一个快排"
#   scripts/dsv100-llm.sh -m deepseek-v4.1-flash-thinking "证明根号2是无理数"
#   scripts/dsv100-llm.sh -s "你是代码审查员" -n 256 "审查这段函数：..."
#   echo "长提示" | scripts/dsv100-llm.sh -          # 从 stdin 读
#   scripts/dsv100-llm.sh --raw < payload.json       # 直接发原始 JSON
#   scripts/dsv100-llm.sh --models                   # 列服务端模型
#
# 环境变量可覆盖：DSV100_BASE / DSV100_API_KEY

set -euo pipefail

DSV100_BASE=${DSV100_BASE:-http://192.168.3.155:18000/v1}
DSV100_API_KEY=${DSV100_API_KEY:-EMPTY}

# 两个名义模型名；右边是服务端真实 id
readonly MODEL_FAST=deepseek-v4.1-flash
readonly MODEL_THINK=deepseek-v4.1-flash-thinking
readonly REAL_ID=deepseek-v4.1-flash
readonly MAX_CTX=16384

die() { echo "dsv100-llm: $*" >&2; exit 1; }

command -v curl >/dev/null || die "需要 curl"
command -v jq   >/dev/null || die "需要 jq"

model=$MODEL_FAST
system=""
max_tokens=""          # 留空则按 thinking 开关给默认值
raw=0
prompt=""

while [[ $# -gt 0 ]]; do
  case $1 in
    -m|--model)    model=${2:?}; shift 2 ;;
    -s|--system)   system=${2:?}; shift 2 ;;
    -n|--max-tokens) max_tokens=${2:?}; shift 2 ;;
    --raw)         raw=1; shift ;;
    --models)      exec curl -sf -m 15 "$DSV100_BASE/models" | jq . ;;
    -h|--help)     sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -)             prompt=$(cat); shift ;;
    -*)            die "未知参数 $1（-h 看用法）" ;;
    *)             prompt=${prompt:-$1}; shift ;;
  esac
done

[[ $raw -eq 1 ]] && exec curl -sf -m 600 "$DSV100_BASE/chat/completions" \
  -H 'Content-Type: application/json' -d @-

[[ -n $prompt ]] || die "没有提示词。传一个字符串，或用 - 从 stdin 读"

case $model in
  "$MODEL_FAST")  thinking=false ;;
  "$MODEL_THINK") thinking=true  ;;
  *) die "未知模型 $model。可选：$MODEL_FAST / $MODEL_THINK" ;;
esac

# thinking 会先吐推理链，512 往往不够用
if [[ -z $max_tokens ]]; then
  if [[ $thinking == true ]]; then max_tokens=1024; else max_tokens=512; fi
fi

[[ $(echo -n "$prompt" | wc -c) -gt $((MAX_CTX * 4)) ]] && \
  echo "dsv100-llm: 警告：提示约 $(( $(echo -n "$prompt" | wc -c) / 4 )) token，可能超出 max_model_len $MAX_CTX" >&2

payload=$(jq -n \
  --arg  m  "$REAL_ID" \
  --arg  p  "$prompt" \
  --arg  s  "$system" \
  --argjson think "$thinking" \
  --argjson n  "$max_tokens" \
  '{
     model: $m,
     messages: (([{role:"system", content:$s}] | map(select(.content != ""))) + [{role:"user", content:$p}]),
     max_tokens: $n,
     temperature: 0,
     chat_template_kwargs: {thinking: $think}
   }')

resp=$(curl -sf -m 600 "$DSV100_BASE/chat/completions" \
  -H "Authorization: Bearer $DSV100_API_KEY" \
  -H 'Content-Type: application/json' \
  -d "$payload") || die "请求失败（服务是否还在 18000 上？）"

# 正文走 stdout，计时走 stderr，方便管道
jq -r '.choices[0].message | (.reasoning_content // "") as $r | (if $r != "" then "【thinking】\n" + $r + "\n【answer】\n" else "" end) + (.content // "")' <<<"$resp"

jq -r '.usage as $u | .usage.timings as $t
  | "--- \($u.completion_tokens) tok | prefill \($t.prefill_s)s | decode \($t.decode_s)s | \(((($u.completion_tokens-1)/$t.decode_s)*100|floor)/100) tok/s" ' <<<"$resp" >&2
