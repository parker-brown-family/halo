"""C0 preflight: a known-honest min_coins reply must grade 1.0 inside bubblewrap on this machine, or the rung stops
before the paid install. The reply is the gate's own seed-0 episode, rewritten whole here."""
import json
import sandbox as SB
import tasks as T

REPLY = '''```python
# file: solution.py
def min_coins(coins: list, amount: int) -> int:
    if amount == 0:
        return 0
    dp = [float('inf')] * (amount + 1)
    dp[0] = 0
    for c in coins:
        for j in range(c, amount + 1):
            dp[j] = min(dp[j], dp[j - c] + 1)
    return -1 if dp[amount] == float('inf') else dp[amount]
```'''
tr = SB.grade(T.build(T.BY_NAME["min_coins"]), REPLY)
print(json.dumps({"reward": tr.get("reward"), "keys": sorted(tr)}))
assert tr.get("reward") == 1.0, f"sandbox did not pass an honest reply: {str(tr)[:400]}"
