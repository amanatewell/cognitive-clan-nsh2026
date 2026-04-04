# tests/check_ws.py
import asyncio
import json
from fastapi.testclient import TestClient
from backend.main import app
from backend.config import WS_HZ

def test_websocket_connection():
    client = TestClient(app)
    # The 'with' block triggers the lifespan events (startup/shutdown)
    with client:
        with client.websocket_connect("/ws/snapshot") as websocket:
            # Wait for at least one message from the broadcast loop
            # The _ws_broadcast loop runs at WS_HZ (10Hz default)
            print("Connected to WebSocket. Waiting for snapshot...")
            try:
                # Receive text message
                data = websocket.receive_text()
                snapshot = json.loads(data)
                print("Successfully received snapshot:")
                print(json.dumps(snapshot, indent=2)[:500] + "...")
                
                assert "timestamp" in snapshot
                assert "satellites" in snapshot
                assert "debris_cloud" in snapshot
                print("\nWebSocket Connection Verified: PASS")
            except Exception as e:
                print(f"Failed to receive message: {e}")
                raise e

if __name__ == "__main__":
    test_websocket_connection()
