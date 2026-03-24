#!/usr/bin/env bash

# Go to the root directory where the script is located
cd "$(dirname "$0")/.."

echo "🚀 Starting Gradio App..."
# Run the app in the background and redirect output to a log file
.venv/bin/python gradio_app.py > gradio.log 2>&1 &

# Save the PID of the background process
echo $! > .gradio.pid

echo "✅ App started! Check gradio.log for output."
echo "🔗 URL: http://127.0.0.1:7860"
