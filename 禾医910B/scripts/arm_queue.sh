#!/bin/bash
# 队列单写者锁：抢同一张卡的两个 watcher 互相 kill，一晚把 h_mix 重启了 4 次（07:18/07:29/
# 07:48/08:03），每轮要 30 分钟 → 整晚 0 产出，卡却一直满负荷。这个包装器把"谁在驱动队列"
# 变成显式的、可查的锁，而不是靠人互相 kill。
#
# 用法：
#   bash scripts/arm_queue.sh status          # 看当前 owner
#   bash scripts/arm_queue.sh arm             # 抢锁并启动 watcher（有活锁则拒绝）
#   bash scripts/arm_queue.sh release         # 主动交锁
#   bash scripts/arm_queue.sh arm --force     # 明知有 owner 仍要接管（先确认对方已停）
cd "$(dirname "$0")/.." || exit 1
LOCK=results/QUEUE.lock
say() { echo "$(date +%m-%d_%H:%M:%S) [arm] $*"; }

info() {
  [ -f "$LOCK" ] || { echo "无锁文件（队列空闲）"; return 1; }
  pid=$(awk -F= '/^pid=/{print $2}' "$LOCK")
  ts=$(awk -F= '/^ts=/{print $2}' "$LOCK")
  who=$(awk -F= '/^who=/{print $2}' "$LOCK")
  alive=0
  kill -0 "$pid" 2>/dev/null && alive=1
  echo "pid=$pid alive=$alive who=$who ts=$ts"
  return $((1 - alive))
}

case "${1:-status}" in
  status) info; exit 0 ;;
  release)
    p=$(awk -F= '/^pid=/{print $2}' "$LOCK" 2>/dev/null)
    [ -n "$p" ] && kill "$p" 2>/dev/null
    rm -f "$LOCK"; say "已释放锁"; exit 0 ;;
  arm)
    if info; then
      [ "$2" = "--force" ] || { say "拒绝启动：已有 owner（上面那行）。先协商谁持有这张卡，"
                                    "或用 arm --force 明确接管。"; exit 3; }
      say "--force：接管前先杀旧 owner"
      p=$(awk -F= '/^pid=/{print $2}' "$LOCK"); kill "$p" 2>/dev/null; sleep 3; kill -9 "$p" 2>/dev/null
    fi
    # 卡上已有我方 NPU 任务时也不许再起一份队列（那正是 4 次重启的成因）
    if ps -eo args --width 200 |
       awk '/[v]itmix_(push|warm|mlphead)\.py|[v]itsize_probe\.py/' | grep -q .; then
      [ "$2" = "--force" ] || { say "拒绝启动：卡上已有我方训练进程在跑（见 ps），"
                                    "那条进程就是现役 owner 的工作，别叠。"; exit 4; }
    fi
    mkdir -p results
    setsid nohup bash scripts/queue_next.sh >> /tmp/queue_next.log 2>&1 < /dev/null &
    p=$!
    sleep 2
    printf 'pid=%s\nts=%s\nwho=%s\n' "$p" "$(date +%s)" "${USER:-unknown}" > "$LOCK"
    say "已启动并占锁：pid=$p（日志 /tmp/queue_next.log）"
    ;;
  *) echo "用法: arm|release|status [--force]"; exit 2 ;;
esac
