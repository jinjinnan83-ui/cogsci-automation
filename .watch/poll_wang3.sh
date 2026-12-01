#!/bin/bash
LOG=/Users/isa/Desktop/认知科学自动化/.watch/wang3.log
SNAP='R=~/projects/pilot_runs/wang2023_nmi_run3
date +%H:%M:%S
echo "proc: $(ps -eo pid,etime,args | grep reproduce_agent | grep -v grep | wc -l) runner(s) alive"
echo "inputs: $([ -f $R/inputs.json ] && echo yes)  locked: $(sha256sum $R/plan.locked.json 2>/dev/null | cut -c1-16)"
python3 - <<"PY"
import json,glob,os,time
R=os.path.expanduser("~/projects/pilot_runs/wang2023_nmi_run3")
ks=glob.glob(os.path.join(R,"logs","kimi","*","response-*.json"))
print("kimi attempts:", len(ks), " deepseek dirs:", len(glob.glob(os.path.join(R,"logs","deepseek","*"))))
for f in sorted(ks, key=os.path.getmtime)[-3:]:
    j=json.load(open(f))
    if "error" in j:
        print("  %s ERR %s" % (time.strftime("%H:%M:%S",time.localtime(os.path.getmtime(f))), j["error"].get("type"))); continue
    ch=j["choices"][0]; m=ch["message"]; u=j.get("usage") or {}
    print("  %s %s ptok=%s ctok=%s tools=%s" % (time.strftime("%H:%M:%S",time.localtime(os.path.getmtime(f))),
        os.path.basename(os.path.dirname(f))[:8], u.get("prompt_tokens"), u.get("completion_tokens"),
        [t["function"]["name"] for t in (m.get("tool_calls") or [])]))
for sub in ("execution","candidate"):
    d=os.path.join(R,sub)
    if os.path.isdir(d):
        items=sorted(os.listdir(d))
        print(sub+":", items[:12], ("...+%d"%(len(items)-12)) if len(items)>12 else "")
for n in ("verification.done.json","final_audit.json","claim_to_source_map.json","figure_audit.json","report.md","failure.json","execution.done.json"):
    p=os.path.join(R,n)
    if os.path.exists(p): print("MARKER", n, os.path.getsize(p))
PY
tail -c 400 ~/projects/pilot_runs/wang2023_nmi_run3.driver.log 2>/dev/null'
for i in $(seq 1 53); do
  { echo "--- snapshot $i @ $(date +%H:%M:%S) ---"; ssh -o ConnectTimeout=15 -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ProxyCommand="ssh -o ConnectTimeout=8 -W 192.168.10.103:22 lecun" -i ~/.ssh/id_ed25519_cibol zzl-jinjinnan@192.168.10.103 "$SNAP" 2>/dev/null; } >> "$LOG" 2>&1
  sleep 45
done
echo "--- poller done @ $(date +%H:%M:%S) ---" >> "$LOG"
