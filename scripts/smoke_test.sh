#!/bin/bash

# Smoke test script for Data Dashboard
# Tests that the app starts and responds correctly

echo "Starting smoke test..."

# Start Streamlit app in background
streamlit run app.py --server.port 8501 --server.headless true &
APP_PID=$!

echo "Started app with PID: $APP_PID"

# Wait for app to start
echo "Waiting for app to start..."
sleep 10

# Check if app is responding
echo "Checking if app responds..."
HTTP_CODE=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:8501)

# Cleanup
echo "Stopping app..."
kill $APP_PID 2>/dev/null
wait $APP_PID 2>/dev/null

# Check result
if [ "$HTTP_CODE" = "200" ]; then
    echo "✅ Smoke test PASSED - App is responding (HTTP $HTTP_CODE)"
    exit 0
else
    echo "❌ Smoke test FAILED - App not responding (HTTP $HTTP_CODE)"
    exit 1
fi
