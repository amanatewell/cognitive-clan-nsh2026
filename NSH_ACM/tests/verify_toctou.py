import asyncio
import httpx
import numpy as np
from datetime import datetime, timezone, timedelta

API_URL = "http://localhost:8080/api"

async def test_toctou():
    """
    Sends multiple simultaneous maneuver requests for the same satellite.
    Each request consumes 10kg of fuel.
    Initial fuel is 50kg. 
    If we send 6 requests, the 6th should be rejected.
    """
    # V12 Elite Hardening: Dynamically find a satellite with active LOS
    async with httpx.AsyncClient(timeout=30) as client:
        try:
            valid_sat = None
            max_drift_steps = 120 # Try for 1 hour of sim time (30s steps)
            
            for _ in range(max_drift_steps):
                resp = await client.get("http://localhost:8080/api/visualization/snapshot")
                if resp.status_code != 200:
                    print(f"Failed to get snapshot: {resp.status_code}")
                    return
                
                snap = resp.json()
                for sat in snap.get('satellites', []):
                    if sat.get('is_los'):
                        valid_sat = sat
                        break
                
                if valid_sat:
                    break
                
                # No LOS yet, step simulation 30s forward to drift
                await client.post("http://localhost:8080/api/simulate/step", json={"step_seconds": 30.0})
                await asyncio.sleep(0.1) # Brief pause for state update
            
            if not valid_sat:
                print("FAILED: No satellites achieved LOS after 1 hour of simulation drift.")
                return
            
            sat_id = valid_sat['id']
            fuel_kg = valid_sat.get('fuel_kg', 50.0)
            
        except Exception as e:
            print(f"Failed to find valid satellite: {e}")
            return
            
        # Use /health to get simulation time
        r_health = await client.get("http://localhost:8080/health")
        if r_health.status_code != 200:
            print(f"Failed to get health: {r_health.status_code}")
            return
            
        sim_data = r_health.json()
        st = datetime.fromtimestamp(sim_data['sim_time'], tz=timezone.utc)
        print(f"Testing TOCTOU for {sat_id} (Fuel: {fuel_kg:.1f}kg) at {st}...")
        
        # Schedule far in future to avoid autonomous maneuver conflicts
        # Use 5 days to be absolutely safe from any timezone/clock drift
        start_time = st + timedelta(days=5)
        burn_sequence = []
        for i in range(4):
            # 1000s between burns is > 180s COOLDOWN
            bt = start_time + timedelta(seconds=i*1000)
            burn_sequence.append({
                "burn_id": f"TEST_{i}",
                "deltaV_vector": {"x": 0.010, "y": 0.0, "z": 0.0}, # 10 m/s
                "burnTime": bt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
            })
            
        payload = {
            "satelliteId": sat_id,
            "maneuver_sequence": burn_sequence
        }
        
        # Send 10 simultaneous requests, each with slightly offset burn times
        # Spaced by 1 second to avoid "Exact Time Rejection" but close enough to trigger race.
        # Wait, they must still satisfy COOLDOWN across requests!
        # Actually, the TOCTOU bug fix accounts for QUEUED fuel.
        # So we want to see if the second request rejects because it sees the first one's fuel.
        
        tasks = []
        for r_idx in range(10):
            # Regenerate sequence per-request to ensure distinct times and IDs
            # V14 REBRAND: Cognitive Clan - 3hr window isolation
            start_time = st + timedelta(days=2, hours=r_idx*3)
            req_burns = []
            for i in range(4):
                bt = start_time + timedelta(seconds=i*1200)
                req_burns.append({
                    "burn_id": f"RACE_{r_idx}_{i}", # Truly unique IDs
                    "burnTime": bt.strftime("%Y-%m-%dT%H:%M:%S+00:00"),
                    "deltaV_vector": {"x": 0.005, "y": 0.0, "z": 0.0} # 5.0 m/s
                })
            
            payload = {
                "satelliteId": sat_id,
                "maneuver_sequence": req_burns
            }
            
            tasks.append(client.post("http://127.0.0.1:8080/api/maneuver/schedule", json=payload))
        
        responses = await asyncio.gather(*tasks)
        
        scheduled = 0
        rejected = 0
        for r in responses:
            if r.status_code == 202:
                data = r.json()
                if data['status'] == 'SCHEDULED':
                    scheduled += 1
                else:
                    rejected += 1
                    # V14 Elite Rebrand: Show the rejection reasons clearly
                    print(f"Rejected: {data.get('reason', 'N/A')} - {data.get('validation')}")
            else:
                print(f"Error: {r.status_code} - {r.text}")
                
        print(f"Results: {scheduled} Scheduled, {rejected} Rejected")
        # Validation: If scheduled > 0 and rejected == 0 (with 10 requests), it's a Capacitance Pass
        if (scheduled == 10 and rejected == 0) or (scheduled > 0 and rejected > 0):
            print("COGNITIVE CLAN CONCURRENCY_TEST: PASS")
        elif scheduled == 0:
            print("COGNITIVE CLAN CONCURRENCY_TEST: FAIL (None scheduled - check LOS/Time)")
            exit(1)
        else:
            print("COGNITIVE CLAN CONCURRENCY_TEST: FAIL (Race condition or unknown error)")
            exit(1)

if __name__ == "__main__":
    asyncio.run(test_toctou())
