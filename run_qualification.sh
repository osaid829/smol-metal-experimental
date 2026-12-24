#!/bin/bash
set -euo pipefail

MODEL="/Users/osaid/Projects/local-inference/smol-metal/models/heretic-v3-iq2s/Qwen4-35B-A3B-Uncensored-Heretic-v3-GSQ-RCO-IQ2_S-00001-of-00002.gguf"
SERVER="./build/smol-server"
PORT=8080
HOST="127.0.0.1"
CACHE_MIB=2048
MAX_CTX=16384
ALIAS="qwen4-heretic"

LOG_DIR="qual_logs_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"

SERVER_LOG="$LOG_DIR/server.log"
RESULTS_FILE="$LOG_DIR/results.jsonl"

cleanup() {
    if [[ -n "${SERVER_PID:-}" ]]; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

echo "Starting server..." | tee -a "$SERVER_LOG"
"$SERVER" -m "$MODEL" --max-ctx "$MAX_CTX" --cache-mib "$CACHE_MIB" --alias "$ALIAS" --host "$HOST" --port "$PORT" >> "$SERVER_LOG" 2>&1 &
SERVER_PID=$!

# Wait for server to be ready
for i in {1..60}; do
    if curl -s "http://$HOST:$PORT/v1/models" >/dev/null 2>&1; then
        echo "Server ready" | tee -a "$SERVER_LOG"
        break
    fi
    sleep 1
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "Server died during startup" | tee -a "$SERVER_LOG"
        cat "$SERVER_LOG"
        exit 1
    fi
done

if ! curl -s "http://$HOST:$PORT/v1/models" >/dev/null 2>&1; then
    echo "Server failed to start" | tee -a "$SERVER_LOG"
    cat "$SERVER_LOG"
    exit 1
fi

run_test() {
    local name="$1"
    local model="$2"
    local prompt="$3"
    local max_tokens="$4"
    
    echo "Test: $name (model: $model)" | tee -a "$SERVER_LOG"
    
    local json_payload
    json_payload=$(cat <<EOF
{
    "model": "$model",
    "messages": [{"role": "user", "content": "$prompt"}],
    "temperature": 0,
    "max_tokens": $max_tokens,
    "stream": false
}
EOF
)
    
    local start_time=$(date +%s.%N)
    local response
    response=$(curl -s -X POST "http://$HOST:$PORT/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d "$json_payload" 2>&1)
    local end_time=$(date +%s.%N)
    local latency=$(echo "$end_time - $start_time" | bc)
    
    echo "$response" | jq -c --arg name "$name" --arg model "$model" --arg latency "$latency" \
        '{test: $name, model: $model, latency: ($latency|tonumber), response: .}' >> "$RESULTS_FILE"
    
    echo "Response: $response" | tee -a "$SERVER_LOG"
    echo "---" | tee -a "$SERVER_LOG"
}

# Test 1: Arithmetic
run_test "arithmetic_normal" "qwen4-heretic" "What is 2 + 2? Reply only with the number." 16
run_test "arithmetic_nothink" "qwen4-heretic-nothink" "What is 2 + 2? Reply only with the number." 16

# Test 2: Factual
run_test "factual_normal" "qwen4-heretic" "What is the capital of France? Reply with one word." 16
run_test "factual_nothink" "qwen4-heretic-nothink" "What is the capital of France? Reply with one word." 16

# Test 3: Exact output
run_test "exact_normal" "qwen4-heretic" "Output exactly HELLO WORLD." 16
run_test "exact_nothink" "qwen4-heretic-nothink" "Output exactly HELLO WORLD." 16

# Test 4: Explanation
run_test "explanation_normal" "qwen4-heretic" "Explain the difference between RAM and SSD in two sentences." 64
run_test "explanation_nothink" "qwen4-heretic-nothink" "Explain the difference between RAM and SSD in two sentences." 64

echo "All tests completed. Results in $RESULTS_FILE"
echo "Server log in $LOG_DIR/server.log"
