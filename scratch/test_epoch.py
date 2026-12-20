from datetime import datetime, timezone

dt = datetime(2022, 8, 23, 17, 19, 0, tzinfo=timezone.utc)
ts = int(dt.timestamp())
print("dt:       ", dt.isoformat())
print("5m dt:    ", dt.replace(minute=15, second=0).isoformat())
print("5m epoch: ", datetime.fromtimestamp(ts // 300 * 300, tz=timezone.utc).isoformat())
print("H4 dt:    ", dt.replace(hour=16, minute=0, second=0).isoformat())
print("H4 epoch: ", datetime.fromtimestamp(ts // 14400 * 14400, tz=timezone.utc).isoformat())
print("D1 dt:    ", dt.replace(hour=0, minute=0, second=0).isoformat())
print("D1 epoch: ", datetime.fromtimestamp(ts // 86400 * 86400, tz=timezone.utc).isoformat())
