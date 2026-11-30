#!/bin/bash
# agent.sh <name> [--gpu] <cmd...> — (Mac, development) one private sandbox per parallel worker on B: the repo (Mac) →
# <work>/dev/<name>/src on A, then → B over CX7; <cmd> runs on B in an glm53f-plus:dev container (cwd = that src,
# test extensions cached in <work>/dev/<name>/ext). --gpu: wait for B's GPU lock first, so only one timed GPU run at a
# time per node (compiles need no lock: build first without --gpu, then run the test with --gpu — the module is reused).
# G53_NODE=A|B|any (default: the agent's home node, see below): with --gpu, any runs on whichever node's GPU lock
# frees first (B is tried first); without --gpu, any means the home node. A is used for single-GPU tests only while the pair is locked for development.
# Output streams here. Sandboxes are removed with: tools/agent.sh <name> --clean (or all: tools/agent.sh all --clean).
set -uo pipefail
cd "$(dirname "$0")/.." && . tools/qlog.sh && . tools/dev.sh
n=${1:?name}; shift
[[ $n =~ ^[a-z0-9-]+$ ]] || bad agent "name: lowercase letters, digits, -"
D=$WORK/dev/$n
if [ "${1:-}" = --clean ]; then
  [ "$n" = all ] && D=$WORK/dev
  on A "rm -rf ${D:?}" && on B "rm -rf ${D:?}" && ok agent "removed $D on A · B"
  exit
fi
lock=""; [ "${1:-}" = --gpu ] && { lock="flock $WORK/cache/gpu.lock"; shift; }
[ $# -gt 0 ] || bad agent "no command"
X=(--exclude .git --exclude .claude --exclude .venv --exclude '__pycache__' --exclude .DS_Store --exclude /ref
   --exclude /results --exclude /.work --exclude build --exclude CLAUDE.md --exclude tools/site.local.sh)
on A "mkdir -p $D/src" && rsync -a --delete "${X[@]}" ./ "$HEAD:$D/src/" || bad agent "copy to A failed"
on A "ssh -n -o BatchMode=yes $WORKER 'mkdir -p $D/src $D/ext' && rsync -a --delete -e 'ssh -o BatchMode=yes' $D/src/ $WORKER:$D/src/" \
  || bad agent "copy A→B failed"
cmd="$(printf '%q ' "$@")"
# home node: G53_NODE, else A for the names in site.local.sh AGENT_HOME_A, else B — compile and timed runs of an agent
# on the same node (the extension cache is per node), so the two GPUs serve two halves of the agents in parallel
home=B; for x in ${AGENT_HOME_A:-}; do [ "$x" = "$n" ] && home=A; done
node=${G53_NODE:-$home}; [ -z "$lock" ] && [ "$node" = any ] && node=$home
# unlocked runs hold the node's gpu.share lock shared: a server window (integrator) takes it exclusive, and they wait
[ -z "$lock" ] && lock="flock -s $WORK/cache/gpu.share"
on A "mkdir -p $D/ext"
run() {  # run <node> <lock prefix>
  on "$1" "$2 docker run --rm --name glm53f-agent-$n-$$ --label project=glm-5.3-flash --user 1000:1000 -e HOME=/tmp \
  -e HF_HOME=/tmp/hf -e G53_EXT_CACHE=/work/dev/$n/ext ${G53_PATCHES:+-e G53_PATCHES=$G53_PATCHES} --gpus all \
  -v $WORK:/work -v $MODELS:/models:ro -w /work/dev/$n/src glm53f-plus:dev $cmd"
}
if [ "$node" != any ]; then run "$node" "$lock"; exit; fi
# any: take the first free GPU lock (flock -n exits 75 when the lock is held), B first; poll every 10 s
while :; do
  for nd in B A; do
    run "$nd" "flock -n -E 75 $WORK/cache/gpu.lock"; rc=$?
    [ $rc = 75 ] || exit $rc
  done
  sleep 10
done
