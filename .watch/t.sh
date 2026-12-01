#!/bin/bash
exec ssh -o ConnectTimeout=10 -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    -o ProxyCommand="ssh -o ConnectTimeout=8 -W 192.168.10.103:22 lecun" \
    -i ~/.ssh/id_ed25519_cibol zzl-jinjinnan@192.168.10.103 "$@"
