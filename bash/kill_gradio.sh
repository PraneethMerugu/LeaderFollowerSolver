#!/usr/bin/env bash

# Go to the root directory where the script is located
cd "$(dirname "$0")/.."

echo "🛑 Stopping Gradio App..."

if [ -f .gradio.pid ]; then
    PID=$(cat .gradio.pid)
    # Check if process is still running
    if ps -p $PID > /dev/null; then
        kill $PID
        echo "✅ Killed process with PID $PID"
    else
        echo "⚠️ Process $PID from .gradio.pid is no longer running."
    fi
    rm .gradio.pid
else
    echo "⚠️ .gradio.pid not found."
fi

# As a fallback, try to find any stray gradio_app.py processes and kill them
PIDS=$(pgrep -f "python gradio_app.py")
if [ ! -z "$PIDS" ]; then
    echo "⚠️ Found orphaned gradio processes, cleaning up..."
    kill $PIDS
    echo "✅ Cleaned up orphaned processes."
fi

echo "✅ All Gradio processes stopped."
