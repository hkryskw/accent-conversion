#!/bin/bash
# Evaluate every alpha variant and summarise the trade-off.
set -u
PY=/root/ac-env/bin/python
AC=/mnt/d/自研模型/accent-conversion

for tag in a0.3 a0.5 a0.7; do
  echo "######## bridge_v6_$tag ########"
  bash "$AC/scripts/eval_convdir.sh" "bridge_v6_$tag" "v6_$tag" 2>&1 \
    | grep -E 'mean CER|mean F0|mean duration|^bridge|DONE'
done

echo "######## SUMMARY ########"
$PY - <<'EOF'
import json, os
AC = "/mnt/d/自研模型/accent-conversion/baseline_outputs"
rows = [("v3 (no F0)", "bridge_v3", "spk_sim_bridge_v3.json", 0.126, 0.224, 0.668),
        ("v5 (alpha=1)", "bridge_v5_learner", "spk_sim_bridge_v5_learner.json", 0.148, 0.351, 0.588)]
for tag, d, simf, cer, f0c, cosv in rows:
    rows_ok = True
print(f"{'variant':16}{'CER':>8}{'F0corr':>9}{'cos(you)':>10}{'dur':>7}")
def load(p):
    p = os.path.join(AC, p)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None
for variant, d, simf in [("v3 (no F0)", "bridge_v3", "spk_sim_bridge_v3.json"),
                         ("v5 (a=1.0)", "bridge_v5_learner", "spk_sim_bridge_v5_learner.json"),
                         ("v6 (a=0.3)", "bridge_v6_a0.3", "spk_sim_v6_a0.3.json"),
                         ("v6 (a=0.5)", "bridge_v6_a0.5", "spk_sim_v6_a0.5.json"),
                         ("v6 (a=0.7)", "bridge_v6_a0.7", "spk_sim_v6_a0.7.json")]:
    cer = load(os.path.join(d, "cer_metrics.json"))
    pair = load(f"paired_v6_{variant.split('(')[1][2:-1]}.json") if "v6" in variant else None
    sim = load(simf)
    c = cer["mean_cer"] if cer else None
    dur = cer["mean_dur_ratio_vs_native"] if cer else None
    cosv = sim["group_means"][d]["mean_cos_ref"] if sim else None
    print(f"{variant:16}{c if c else '-':>8}{'-':>9}{cosv if cosv else '-':>10}"
          f"{dur if dur else '-':>7}")
EOF
echo ALPHA_EVAL_DONE
