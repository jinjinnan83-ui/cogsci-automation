#!/bin/bash
# Watches run3 until it finishes (report.md / failure.json / process gone). 90 s cadence, 4 h cap.
LOG=/Users/isa/Desktop/认知科学自动化/.watch/wang3b.log
SNAP='R=~/projects/pilot_runs/wang2023_nmi_run3
date +%H:%M:%S
alive=$(ps -eo args | grep -c "[r]eproduce_agent.py")
echo "runner_alive: $alive  containers: $(ps -eo args | grep -c "[b]wrap")"
for n in verification.done.json execution.done.json final_audit.json claim_to_source_map.json figure_audit.json report.md failure.json; do
  [ -f $R/$n ] && echo "MARKER $n $(stat -c%s $R/$n)"
done
python3 - <<"PY"
import json,glob,os,time
R=os.path.expanduser("~/projects/pilot_runs/wang2023_nmi_run3")
ks=sorted(glob.glob(R+"/logs/kimi/*/response-*.json"), key=os.path.getmtime)
last=None
for f in ks[-3:]:
    j=json.load(open(f))
    if "error" in j: print("  last ERR", j["error"].get("type")); continue
    ch=j["choices"][0]; u=j.get("usage") or {}
    last=(time.strftime("%H:%M:%S",time.localtime(os.path.getmtime(f))), os.path.basename(os.path.dirname(f))[:8],
          u.get("prompt_tokens"), u.get("completion_tokens"),
          [t["function"]["name"] for t in (ch["message"].get("tool_calls") or [])])
if last: print("  last step %s %s ptok=%s ctok=%s tools=%s" % last)
print("  steps:", len(ks), "exec dirs:", sorted(os.listdir(os.path.join(R,"execution"))))
PY
tail -c 300 ~/projects/pilot_runs/wang2023_nmi_run3.driver.log 2>/dev/null'
for i in $(seq 1 160); do
  OUT=$(ssh -o ConnectTimeout=15 -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ProxyCommand="ssh -o ConnectTimeout=8 -W 192.168.10.103:22 lecun" -i ~/.ssh/id_ed25519_cibol zzl-jinjinnan@192.168.10.103 "$SNAP" 2>/dev/null)
  { echo "--- snapshot $i @ $(date +%H:%M:%S) ---"; echo "$OUT"; } >> "$LOG" 2>&1
  if echo "$OUT" | grep -qE "MARKER (report.md|failure.json)|runner_alive: 0"; then
    echo "=== RUN3 FINISHED/STOPPED at $(date +%H:%M:%S) (snapshot $i) ===" >> "$LOG"
    exit 0
  fi
  sleep 90
done
echo "=== watcher cap reached at $(date +%H:%M:%S) ===" >> "$LOG"
