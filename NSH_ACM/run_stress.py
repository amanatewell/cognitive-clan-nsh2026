# Run_stress.py
import subprocess
import time
import sys

# Start server
print("Starting server...")
proc = subprocess.Popen(
    [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000"],
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE
)

time.sleep(3)  # Wait for startup

try:
    print("Running stress test...")
    res = subprocess.run([sys.executable, "stress_test.py"], capture_output=True, text=True)
    print(res.stdout)
    if res.stderr:
        print("STDERR:", res.stderr)
finally:
    print("Terminating server...")
    proc.terminate()
    proc.wait()

sys.exit(res.returncode)
