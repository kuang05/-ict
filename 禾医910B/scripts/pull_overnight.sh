#!/usr/bin/env bash
# 云端自主任务的结果拉取器：轮询 → 完成后自动下载并打印摘要。
# 用法: bash scripts/pull_overnight.sh [router_push|cond_decode] [max_wait_min]
set -u
TASK="${1:-router_push}"
MAXW="${2:-360}"
HOST="modelarts-dev"
BASE="/home/ma-user/work/new/results"
case "$TASK" in
  router_push) REMOTE="${BASE}/router_push.json"; LOG="/tmp/push.log" ;;
  cond_decode) REMOTE="${BASE}/conditional_decode_v2.json"; LOG="/tmp/ov.log" ;;
  vitmix) REMOTE="${BASE}/vitmix_push.json"; LOG="/tmp/vitmix4.log" ;;
  vitmix_u4mix) REMOTE="${BASE}/vitmix_u4mix.json"; LOG="/tmp/queue_next.log" ;;
  vitmix_u6mix) REMOTE="${BASE}/vitmix_u6mix.json"; LOG="/tmp/queue_next.log" ;;
  vitmix_warm) REMOTE="${BASE}/vitmix_warm.json"; LOG="/tmp/queue_next.log" ;;
  member_diversity) REMOTE="${BASE}/member_diversity.json"; LOG="/tmp/div2.log" ;;
  member_select) REMOTE="${BASE}/member_select.json"; LOG="/tmp/queue_next.log" ;;
  queue) REMOTE="${BASE}/member_select.json"; LOG="/tmp/queue_next.log" ;;
  *) echo "unknown task: $TASK（可选 router_push|cond_decode|vitmix|vitmix_u4mix|vitmix_u6mix|vitmix_warm|member_diversity|member_select|queue）"; exit 2 ;;
esac
LOCAL="results/$(basename "$REMOTE")"
PROG="${LOCAL}.progress"
SLEEP=180

echo "[pull] 任务=${TASK}，最多等 ${MAXW} 分钟"
waited=0
while [ "$waited" -lt $((MAXW * 60)) ]; do
  if scp -q -o BatchMode=yes -o StrictHostKeyChecking=no "${HOST}:${REMOTE}.progress" "${PROG}" 2>/dev/null; then
    st=$(python -c "import json;print(json.load(open(r'${PROG}')).get('stage','?'))" 2>/dev/null || echo "?")
    echo "[pull] $(date +%H:%M:%S) 阶段: ${st}"
  fi
  if scp -q -o BatchMode=yes -o StrictHostKeyChecking=no "${HOST}:${REMOTE}" "${LOCAL}" 2>/dev/null; then
    echo "[pull] ✅ 已下载 ${LOCAL}"
    python - "$LOCAL" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
print("=" * 60)
if "configs" in d:
    print("路由器配置搜索结果（目标 ≥0.90）")
    for k, v in d["configs"].items():
        print("  %-20s lr=%-7g ep=%-3d bal=%-5s val=%.4f  pd_test=%.4f"
              % (k, v["lr"], v["ep"], v["balanced"], v["best_val"], v["pd_test_crop"]))
    print("-" * 60)
    print("最佳 pd_test 作物准确率 =", d.get("best_pd_test_crop"))
    print("是否达标(≥90%%) =", d.get("reached_target"))
    if d.get("reached_target"):
        print("→ 条件化解码的门槛已具备，可继续兑现 +7.74pp 的上界")
    else:
        print("→ 门槛未达：条件化解码在当前数据下不可行（记录为证伪）")
elif "conditional_decode" in d:
    cd = d["conditional_decode"]
    print("条件化解码 基线 test =", cd["test"]["baseline_tta4"])
    print("  t     val      test     Δtest")
    for t in cd["val"]["sweep"]:
        print("  %-4s %.4f  %.4f  %+.2fpp" % (t, cd["val"]["sweep"][t]["top1"],
                                               cd["test"]["sweep"][t]["top1"],
                                               cd["test"]["sweep"][t]["delta_pp"]))
elif "aborted" in d:
    print("中止于", d["aborted"])
    for l in d.get("log", [])[-6:]:
        print("  ", l)
else:
    b = d.get("baseline3") or d.get("baseline")
    if b:
        print("交付基线  val=%.4f test=%.4f w=%s" % (b["val"], b["test"], b.get("weights")))
    for key in ("runs", "single"):
        for tag, v in (d.get(key) or {}).items():
            print("  %-18s val=%-8s test=%-8s" %
                  (key + ":" + tag, v.get("best_val", v.get("val")),
                   v.get("test_bestflip", v.get("test"))))
    for tag, v in (d.get("fusion") or {}).items():
        f = v.get("full", v)
        print("  融合 %-26s val=%-8s test=%-8s Δ=%s CI=%s %s" %
              (tag, f.get("val"), f.get("test"),
               v.get("delta_pp", v.get("delta_vs_baseline_pp")),
               v.get("ci95_pp", v.get("delta_ci95_pp")),
               "入选" if v.get("adopted") else ""))
    if d.get("verdict"):
        print("裁定:", d["verdict"])
    if d.get("log"):
        print("最后几行日志:")
        for l in d["log"][-6:]:
            print("  ", l)
print("=" * 60)
PY
    exit 0
  fi
  sleep ${SLEEP}
  waited=$((waited + SLEEP))
done

echo "[pull] ⏱ 超时。可重跑本脚本，或查看日志："
echo "       ssh ${HOST} 'tail -30 ${LOG}'"
exit 1
