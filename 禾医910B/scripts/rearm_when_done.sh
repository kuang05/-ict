#!/bin/bash
# 一次性"接力重启"：等当前 watcher 退出后，用 arm_queue.sh 正常占锁再起一轮。
#
# 为什么需要它：queue_next.sh 的守卫在**脚本启动时**读过一次结果文件，
# 12:39 那次 arm 就是被一份 ep01 都没跑完的 stub json 骗过，把 u4mix 静默跳过了；
# v12 已经改成 `is_done()`（读内容判断完整性），但**正在跑的 watcher 仍握旧 inode**，
# 所以它跑完 u6mix + 终选就会退出，卡会空在那里到明早——除非有人重新 arm。
#
# 这个脚本自己**不起任何 NPU 任务**：它只是等 pid 消失，然后调用既有的 arm_queue.sh，
# 由后者执行原有的单写者规矩（锁里有活人就拒绝、卡上有活任务就拒绝）。
# 用法：setsid nohup bash scripts/rearm_when_done.sh <watcher_pid> > logs/rearm.log 2>&1 &
cd /home/ma-user/work/new || exit 1
TARGET=${1:?需要当前 watcher 的 pid}
say() { echo "$(date +%m-%d_%H:%M:%S) $*" | tee -a logs/rearm.log; }

say "守着 watcher pid=$TARGET，等它退出后重新 arm（v12 语义）"
while kill -0 "$TARGET" 2>/dev/null; do sleep 60; done
say "watcher $TARGET 已退出；当前 NPU 活口："
ps -eo pid,etime,args --width 200 | awk '/[v]itmix_|[v]itsize_|[e]xport_members/ {print "   ", $0}' | head -5
sleep 120   # 给 teardown 时间把 HBM 还干净，避免新 watcher 立刻抢卡
say "调用 arm_queue.sh arm"
bash scripts/arm_queue.sh arm 2>&1 | tee -a logs/rearm.log
say "完成；锁内容："
cat results/QUEUE.lock 2>/dev/null | tee -a logs/rearm.log
