#!/bin/bash
# 停止所有运行的API服务

echo "Stopping API services..."

# 停止共识API
if [ -f "deployment/consensus_api.pid" ]; then
    PID=$(cat deployment/consensus_api.pid)
    if kill -0 $PID 2>/dev/null; then
        echo "Stopping consensus API (PID: $PID)..."
        kill $PID
        echo "✓ Consensus API stopped"
    else
        echo "Consensus API not running"
    fi
    rm deployment/consensus_api.pid
else
    echo "No consensus API PID file found"
fi

# 停止恶意API
if [ -f "deployment/malicious_api.pid" ]; then
    PID=$(cat deployment/malicious_api.pid)
    if kill -0 $PID 2>/dev/null; then
        echo "Stopping malicious API (PID: $PID)..."
        kill $PID
        echo "✓ Malicious API stopped"
    else
        echo "Malicious API not running"
    fi
    rm deployment/malicious_api.pid
else
    echo "No malicious API PID file found"
fi

echo ""
echo "All APIs stopped"