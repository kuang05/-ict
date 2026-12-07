#!/bin/bash
## v15：AICore 改取 10 秒内 5 次采样的最大值（epoch 边界瞬时为 0，单采样会误判）。
## v14：假跑判据加入 AICore（≥20% 一律不杀）——解冻主干的臂是 NPU 饱和/CPU 很低，只看 CPU 会再误杀。
## v13：纯 CPU 步骤改走 wait_cpu（不再被 NPU 负载闸门挂住，见 wait_cpu 上方注释）。
# 910B 实验接力队列 v11（setsid 脱离会话；每步打 EXIT_*=，判定只看日志不看 ssh 退出码）
#
# v11 修两个 12:24 才暴露出来的真问题：
#   ① 看门狗**一次**低 CPU 采样就杀整组——h_mlp256 跑到 ep04（还剩两轮）被当成假跑杀掉，
#      而同一天正常训练的低谷窗也会掉到 20% 附近，单窗口判据太脆。现在要求
#      **连续两个窗口 <10% 且日志字节数没有增长**才动手（日志在长就说明还在推进）。
#   ② `step()` 的"结果文件存在=完成"被这个半成品 json 骗了：vitmix_*.py 在闸门之后就落盘，
#      `done` 只在结尾写，于是 rc=99 被判成"完成"、整步不再重排。现在改成 `is_done()`：
#      必须有 done / 非空 runs / verdict 才算完成。
#   ③ 顺手修了 runwd 的循环变量 `i` 把 step 的 `i` 冲掉（日志里那个"第 0 次失败"就是它）。
#
# v10 补的是 v9 的一个真实事故：step() 先过闸门、再看结果文件，
# 于是"08:16 判断没结果 → 排队等到 10:11 → 放行起跑"，而 10:16 上一份 h_mix 刚好落盘——
# 同一个已经跑完、结论已经是负数的任务被重烧了 2 小时。现在闸门回来后会**重新检查一次结果文件**。
#
# v9 加**假跑看门狗**。今晚三次实测同一种故障：任务被拉起来、HBM 分配了、DataLoader worker
# 也 fork 出来了，但整组 CPU 时间几乎不涨（h_mix 11 分钟只用 63 秒 CPU、worker 各 1~6 秒、
# AICore 0%），原因是昇腾算子编译路径被同租户占着。这种状态下 7 小时硬超时会整段烧光，
# 而日志看上去一切"正常"。规则：会话内进程组的 CPU 增量 / 墙钟增量 连续 6 分钟 < 10%
# 就杀掉整组，记 rc=99，交给负载闸门稍后重排——宁可排队等，也不假装在训练。
cd /home/ma-user/work/new || exit 1
PY=/home/ma-user/anaconda3/envs/PyTorch-2.1.0/bin/python
L=/tmp/queue_next.log
say() { echo "$(date +%m-%d_%H:%M:%S) $*" | tee -a "$L"; }

# 会话内所有进程的累计 CPU 秒（/proc/<pid>/stat 第 5 列是 session，14/15 是 utime/stime，HZ=100）
pg_cpu() { awk -v s="$1" '$5==s{t+=$14+$15} END{print int(t/100)}' /proc/[0-9]*/stat 2>/dev/null; }

# runwd <名字> <硬超时> <命令...>：带看门狗地跑一步
runwd() {
  n=$1; tmo=$2; shift 2
  setsid nice -n 5 timeout -k 60 "$tmo" "$@" >>"$L" 2>&1 &
  lead=$!
  sleep 60
  sid=$(ps -o sid= -p "$lead" 2>/dev/null | tr -d ' '); [ -z "$sid" ] && sid=$lead
  wd_i=0; prev=$(pg_cpu "$sid"); strike=0; prev_lg=$(wc -c <"$L" 2>/dev/null); [ -z "$prev_lg" ] && prev_lg=0
  # 配额核数：cgroup 的 quota/period，读不到就退回 nproc（本机配额是 24，nproc 会报 192）
  Q=$(awk '{print $1}' /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null)
  P=$(awk '{print $1}' /sys/fs/cgroup/cpu/cpu.cfs_period_us 2>/dev/null)
  if [ -n "$Q" ] && [ -n "$P" ] && [ "$Q" -gt 0 ]; then quota=$((Q / P)); else quota=$(nproc); fi
  while kill -0 "$lead" 2>/dev/null; do
    sleep 60; wd_i=$((wd_i + 1))
    cur=$(pg_cpu "$sid"); [ -z "$cur" ] && cur=$prev
    if [ $((wd_i % 6)) -eq 0 ]; then
      span=360; gain=$((cur - prev))
      pct=$((gain * 100 / span))                 # 相对"单核满速"的倍数（百分数）
      cap=$((pct / quota))                       # 相对整卡配额的占用率
      say "[wd] $n 组CPU增量 ${gain}s/${span}s = ${pct}%单核 ≈ ${cap}%配额(${quota}核)"
      # 判据：整组连一个核都用不到（<10% 单核）就是卡在设备/编译锁上的"假跑"，
      # 今晚实测 h_mix 卡死时是 8.6% 单核，正常训练是 400~500% 单核，分界很干净
      lg=$(wc -c <"$L" 2>/dev/null); [ -z "$lg" ] && lg=$prev_lg
      # AICore 才是"卡到底有没有在算"的直接证据。12:24 误杀 h_mlp256 之后加了"日志零增长"这一条，
      # 但解冻主干的臂是 **NPU 饱和、CPU 反而很低**（16:25 实测 u4mix：CPU 26% 单核、AICore 97%），
      # 只看 CPU 就会把健康任务再杀一次。所以：AICore ≥20% 一律不判假跑。
      # 单次采样不可靠：16:31 实测 u4mix 健康在跑，但 epoch 边界的瞬时 AICore 就是 0
      # （HBM 仍占 30.5GB）。所以取 10 秒内 5 次的**最大值**，只要有一次在算就不算假跑。
      ai=0
      for s in 1 2 3 4 5; do
        v=$(npu-smi info 2>/dev/null | grep -oE "\| *[0-9]+ +[0-9]+ / [0-9]+ +[0-9]+/ *[0-9]+" | head -1 | awk "{print \$2}")
        v=${v:-0}
        [ "$v" -gt "$ai" ] && ai=$v
        sleep 2
      done
      if [ "$pct" -lt 10 ] && [ "$ai" -ge 20 ]; then
        say "[wd] $n CPU 低(${pct}%单核)但 AICore=${ai}%，判为 NPU 饱和而非假跑，计数清零"
        strike=0
      elif [ "$pct" -lt 10 ]; then
        if [ "$lg" != "$prev_lg" ]; then
          say "[wd] $n CPU 低但日志在长（$prev_lg→$lg），不算假跑，计数清零"
          strike=0
        else
          strike=$((strike + 1))
          say "[wd] $n 低 CPU 且日志未动，连续第 $strike 个窗口（$lg 字节）"
          if [ "$strike" -ge 2 ]; then
            say "[wd] $n 判为假跑（两个窗口 <10% 单核且日志零增长），杀掉整组"
            kill -9 -"$sid" 2>/dev/null; kill -9 "$lead" 2>/dev/null
            say "EXIT_$n=99"
            return 99
          fi
        fi
      else
        strike=0
      fi
      prev_lg=$lg
    fi
    prev=$cur
  done
  wait "$lead" 2>/dev/null; rc=$?
  say "EXIT_$n=$rc"
  return $rc
}

busy() { ps -eo args --width 200 |
        awk '/[v]itmix_(push|warm|mlphead)\.py|[v]itsize_probe\.py|[e]xport_members_extra\.py/' |
        grep -q .; }
wait_npu() {
  lim=${1:-20}; cap=${2:-360}; w=0
  while :; do
    if busy; then say "[gate] 卡上已有我方 NPU 任务，等 3 分钟（累计 ${w}）"; sleep 180; w=$((w + 3)); continue; fi
    l=$(awk '{print $1}' /proc/loadavg)
    ok=$(awk -v a="$l" -v b="$lim" 'BEGIN{print (a<b)?1:0}')
    [ "$ok" = "1" ] && { say "[gate] loadavg=$l < $lim 且卡上空闲，放行（已等 ${w} 分钟）"; return 0; }
    [ "$w" -ge "$cap" ] && { say "[gate] 等满 ${cap} 分钟仍 loadavg=$l，试跑一次（看门狗兜底）"; return 0; }
    say "[gate] loadavg=$l ≥ $lim，等 3 分钟（累计 ${w}）"; sleep 180; w=$((w + 3))
  done
}

# 纯 CPU 步骤（$CPUENV 开头、不带 ASCEND_*）不该等"NPU 负载闸门"：
# 15:36 就出现过卡完全空着、而 select 因为 loadavg=39.55 被挂住要等满 360 分钟。
# 给它一个轻闸门：等 loadavg 回到配额以内，最多 30 分钟，到点照跑。
wait_cpu() {
  lim=${1:-24}; cap=${2:-30}; w=0
  while :; do
    l=$(awk '{print $1}' /proc/loadavg)
    ok=$(awk -v a="$l" -v b="$lim" 'BEGIN{print (a<b)?1:0}')
    [ "$ok" = "1" ] && { say "[cpu-gate] loadavg=$l < $lim，放行（已等 ${w} 分钟）"; return 0; }
    [ "$w" -ge "$cap" ] && { say "[cpu-gate] 等满 ${cap} 分钟仍 loadavg=$l，CPU 步骤照跑"; return 0; }
    say "[cpu-gate] loadavg=$l ≥ $lim，等 3 分钟（累计 ${w}）"; sleep 180; w=$((w + 3))
  done
}

# step <名字> <次数> <硬超时> <结果文件(没有写 -)> <命令...>
# 结果文件"存在"不等于"跑完"：训练脚本在闸门之后就落盘、done 只写在结尾，
# 所以必须读内容判断完整性，否则半成品会把整步误判成完成（12:24 的 mlphead 就是这样）。
is_done() {
  [ "$1" = "-" ] && return 1
  $PY -c "import json,sys
try:
    d = json.load(open(sys.argv[1]))
except Exception:
    sys.exit(1)
ok = bool(d.get('done')) or bool(d.get('runs')) or bool(d.get('verdict'))
sys.exit(0 if ok else 1)" "$1" 2>/dev/null
}

step() {
  n=$1; tries=$2; tmo=$3; done_f=$4; shift 4
  case "$*" in *ASCEND*) need_npu=1;; *) need_npu=0;; esac
  for st_i in $(seq 1 "$tries"); do
    if [ "$need_npu" = "1" ]; then wait_npu 20 360; else wait_cpu 24 30; fi
    # 闸门可能等了几十分钟，回来时必须**重新看一眼结果文件**：
    # 10:11 这次就是守卫在 08:16 判断"没结果"→排队等卡→10:11 放行→10:16 别人那份才落盘，
    # 于是同一个已经跑完的 h_mix 又被重烧了一遍（而它的结论早就是负的）。
    if is_done "$done_f"; then
      say "[$n] 闸门后发现 $done_f 已完成，跳过（避免重复起跑）"; return 0
    fi
    say "[run] $n #$st_i (cap $tmo)"
    runwd "$n" "$tmo" "$@"; rc=$?
    [ $rc -eq 0 ] && return 0
    if is_done "$done_f"; then
      say "[$n] rc=$rc 但结果文件内容完整（多半是 teardown 挂住），视为完成"; return 0
    fi
    say "[$n] 第 $st_i 次失败 rc=$rc 且结果不完整，15 分钟后重排"; sleep 900
  done
  return 1
}
has_run() { $PY -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if sys.argv[2] in (d.get('runs') or {}) else 1)" "$1" "$2" 2>/dev/null; }
J=results
CPUENV="env OMP_NUM_THREADS=4"
ASCENV="env ACL_OP_COMPILER_CACHE_MODE=force ACL_OP_COMPILER_CACHE_DIR=/home/ma-user/work/new/op_cache ASCEND_PROCESS_LOG_PATH=/home/ma-user/work/new/ascend_log OMP_NUM_THREADS=8"

say "队列 v14 启动（假跑判据含 AICore；CPU 步骤不等 NPU 闸门）（CPU 步骤不再等 NPU 闸门；is_done 判完成；两窗口假跑判据）"
[ -f $J/vit_size_probe.json ] || step size 1 40m $J/vit_size_probe.json $ASCENV "$PY" -u model/vitsize_probe.py --out $J/vit_size_probe.json
[ -f $J/export_members.json ] || say "[skip] export_extra 已主动砍掉（编译锁拖死，见 OVERNIGHT）；负载稳定后可手动重跑"
[ -f $J/member_select_early.json ] || step select_early 1 90m $J/member_select_early.json $CPUENV "$PY" -u model/member_select.py --out $J/member_select_early.json

if ! has_run $J/vitmix_push.json h_mix && [ ! -f $J/vitmix_h_mix.json ]; then
  step h_mix 3 7h $J/vitmix_h_mix.json $ASCENV "$PY" -u model/vitmix_push.py --plans h_mix --max-min 300 --out $J/vitmix_h_mix.json
fi
# mlphead 主动跳过（不重排）：h_mlp256 跑到 ep04 被看门狗杀掉，成员概率已抢救到
# results/_vitmix_probs_h_mlp256.npz（**val 0.7660 / test 0.7124**，相对 pn9 +0.46/−0.22pp）
# 并写了 results/vitmix_mlphead_salvage.json。头这一层已经被 ablate_members/swap_a_layer
# 两次独立判死（融合层到顶），再花 4 小时补 h_mlp128 不改变任何结论。
say "[skip] mlphead 不再重排（h_mlp256 成员已抢救并评分；h_mlp128 与结论无关）"
if ! has_run $J/vitmix_push.json u4mix && ! is_done $J/vitmix_u4mix.json; then
  step u4mix 2 9h $J/vitmix_u4mix.json $ASCENV "$PY" -u model/vitmix_push.py --plans u4mix --max-min 300 --out $J/vitmix_u4mix.json
fi
if ! has_run $J/vitmix_push.json u6mix && ! is_done $J/vitmix_u6mix.json; then
  step u6mix 2 11h $J/vitmix_u6mix.json $ASCENV "$PY" -u model/vitmix_push.py --plans u6mix --max-min 300 --out $J/vitmix_u6mix.json
fi
# warm（从 h_mix 热启动）已经砍掉：h_mix 跑完 5 轮的真实终值是 val 0.7474 / test 0.6858，
# 比它要继承的 pn9（0.7614 / 0.7146）低 1.40 / 2.88pp，"从一个更差的主干出发"没有意义。
# 成员概率已备份在 results/_vitmix_probs_h_mix.keep.npz，仍可作第 4 路参与终选。
say "[skip] warm --from-run h_mix 砍掉（h_mix 终值 val 0.7474/test 0.6858 < pn9 0.7614/0.7146）"
step select 1 90m $J/member_select.json $CPUENV "$PY" -u model/member_select.py --out $J/member_select.json
say "队列 v11 全部跑完"
