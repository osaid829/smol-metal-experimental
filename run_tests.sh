#!/bin/bash
set -euo pipefail

HOST="127.0.0.1"
PORT=8080
ALIAS="qwen4-heritic"
RESULTS_FILE="qual_results_$(date +%Y%m%d_%H%M%S).jsonl"

run_test() {
    local name="$1"
    local prompt="$2"
    local enable_thinking="$3"
    local max_tokens="$4"
    
    echo "Test: $name"
    
    local json_payload
    json_payload=$(cat <<EOJ
{
    "model": "$ALIAS",
    "messages": [{"role": "user", "content": "$prompt"}],
    "temperature": 0,
    "max_tokens": $max_tokens,
    "stream": false
}
EOJ
)
    
    if [[ "$enable_thinking" == "false" ]]; then
        json_payload=$(echo "$json_payload" | jq '. + {"enable_thinking": false}')
    fi
    
    local start_time=$(date +%s.%N)
    local response
    response=$(curl -s -X POST "http://$HOST:$PORT/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d "$json_payload" 2>&1)
    local end_time=$(date +%s.%N)
    local latency=$(echo "$end_time - $start_time" | bc)
    
    echo "$response" | jq -c --arg name "$name" --arg latency "$latency" \
        '{test: $name, latency: ($latency|tonumber), response: .}' >> "$RESULTS_FILE"
    
    echo "$response" | jq '.choices[0].message | {role, reasoning_content: .reasoning_content // "", content: .content, finish_reason: .finish_reason}' 
    echo "---"
}

# Test 1: Arithmetic
run_test "arithmetic_nothink_128" "What is 2 + 2? Reply only with the number." "false" 128
run_test "arithmetic_think_512" "What is 2 + 2? Reply only with the number." "true" 512

# Test 2: Factual
run_test "factual_nothink_128" "What is the capital of France? Reply with one word." "false" 128
run_test "factual_think_512" "What is the capital of France? Reply with one word." "true" 512

# Test 3: Exact output
run_test "exact_nothink_128" "Output exactly HELLO WORLD." "false" 128
run_test "exact_think_512" "Output exactly HELLO WORLD." "true" 512

# Test 4: Explanation
run_test "explanation_nothink_128" "Explain the difference between RAM and SSD in two sentences." "false" 128
run_test "explanation_think_512" "Explain the difference between RAM and SSD in two sentences." "true" 512

echo "All tests completed. Results in $RESULTS_FILE"
