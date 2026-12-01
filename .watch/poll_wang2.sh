#!/bin/bash
# Watch wang2023_nmi_run2: one compact snapshot line-block every 45s.
LOG=/Users/isa/Desktop/认知科学自动化/.watch/wang2.log
snap() {
  ssh -o ConnectTimeout=10 hinton 'R=~/projects/pilot_runs/wang2023_nmi_run2
python3 - <<"PY"
import json,glob,os
R=os.path.expanduser("~/projects/pilot_runs/wang2023_nmi_run2")
import time
print("T", time.strftime("%H:%M:%S"))
for n in sorted(os.listdir(R)):
    p=os.path.join(R,n)
    if os.path.isfile(p):
        print(" F", n, os.path.getsize(p), time.strftime("%H:%M:%S", time.localtime(os.path.getmtime(p))))
for sub in ("execution","candidate"):
    d=os.path.join(R,sub)
    if os.path.isdir(d):
        for n in sorted(os.listdir(d))[:40]:
            p=os.path.join(d,n)
            try: sz=os.path.getsize(p)
            except OSError: sz=-1
            print(" D", sub+"/"+n, sz, time.strftime("%H:%M:%S", time.localtime(os.path.getmtime(p))))
ks=glob.glob(os.path.join(R,"logs","kimi","*","response-*.json"))
print(" KIMI steps", len(ks))
for f in sorted(ks, key=os.path.getmtime)[-3:]:
    j=json.load(open(f))
    if "error" in j: print("  err", j["error"].get("type")); continue
    ch=j["choices"][0]; m=ch["message"]
    print("  ", os.path.basename(os.path.dirname(f))[:8], ch.get("finish_reason"),
          [t["function"]["name"] for t in (m.get("tool_calls") or [])],
          "ptok", j.get("usage",{}).get("prompt_tokens"))
print(" DEEPSEEK", len(glob.glob(os.path.join(R,"logs","deepseek","*"))))
PY' 2>/dev/null
}
for i in $(seq 1 34); do
  { echo "--- snapshot $i @ $(date +%H:%M:%S) ---"; snap; } >> "$LOG" 2>&1
  sleep 45
done
echo "--- poller done @ $(date +%H:%M:%S) ---" >> "$LOG"
