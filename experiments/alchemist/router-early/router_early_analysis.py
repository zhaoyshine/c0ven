"""Stream a c0ven profile and measure what moving the router ahead of the shared expert can pull into the CPU wait."""
import argparse
import json
from collections import Counter, defaultdict

SPAN = b'"event":"span"'


def pct(xs, q):
    if not xs:
        return 0.0
    s = sorted(xs)
    i = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[i]


def qtable(name, xs):
    if not xs:
        return f"| {name} | 0 | - | - | - | - |"
    return (f"| {name} | {len(xs)} | {sum(xs) / len(xs):.2f} | {pct(xs, 0.5):.2f} | "
            f"{pct(xs, 0.9):.2f} | {max(xs):.2f} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("profile")
    ap.add_argument("--layers", type=int, default=48)
    ap.add_argument("--max-steps", type=int, default=0)
    args = ap.parse_args()

    buf = defaultdict(list)
    pending = []
    counters = Counter()
    layers = args.layers

    per = {k: defaultdict(list) for k in
           ("rbf", "sg", "su", "rg", "sw", "seg_gap", "win", "cex",
            "g1span", "g1max", "g2span", "g2max", "obs_adv", "struct_adv")}
    step_a, step_b, step_ag, step_bg, step_win, step_parts, step_x = [], [], [], [], [], [], []
    step_oa, step_sa = [], []
    split_layers = 0
    no_split_layers = 0
    order_ok = 0
    order_bad = 0
    sw_to_split = 0
    extra_to_split = Counter()
    gap_count_before_rg = 0
    gap_sum_before_rg = 0
    win_ge_a = 0
    win_ge_b = 0
    win_n = 0
    layers_g1_overlap = 0
    layers_g2_overlap = 0
    layers_g1_max_router = 0
    layers_g2_max_rg = 0
    split_a1 = Counter()
    split_a0 = Counter()
    step_layer_counts = []
    step_cex = []
    step_rg = 0

    def process(ch):
        nonlocal split_layers, no_split_layers, order_ok, order_bad, sw_to_split
        nonlocal gap_count_before_rg, gap_sum_before_rg
        nonlocal win_ge_a, win_ge_b, win_n, step_rg
        nonlocal layers_g1_overlap, layers_g2_overlap, layers_g1_max_router, layers_g2_max_rg

        by = defaultdict(list)
        cex = []
        for i, (name, dur, lay, a1, st) in enumerate(ch):
            if name == "cpu.expert":
                cex.append(i)
            else:
                by[(name, lay)].append(i)

        rg_idx = [i for i, (n, d, l, a1, st) in enumerate(ch) if n == "router_group"]
        if not rg_idx:
            return False
        step_rg += len(rg_idx)
        step_cex.append(len(cex))
        step_layer_counts.append(len(set(ch[i][2] for i in rg_idx)))
        a_sum = b_sum = ag_sum = bg_sum = w_sum = oa_sum = sa_sum = 0.0
        n_layers = 0
        for i in rg_idx:
            l = ch[i][2]
            if l >= layers:
                continue
            mg = [k for k in by[("moe_gate_up_g", l)] if k > i]
            if not mg:
                counters["no_moe_gate"] += 1
                continue
            j = mg[0]
            sw = [k for k in by[("swiglu_a8", l)] if i < k < j]
            if len(sw) != 1:
                counters["swiglu_not_one"] += 1
                continue
            swi = sw[0]
            c = [k for k in cex if i < k < j]
            boundary = c[0] if c else j
            hc = [k for k in by[("hc_up_mix_xmx", l)] if k < i]
            if not hc:
                counters["no_hc_up"] += 1
                continue
            start = hc[-1]
            rb = [k for k in by[("mv_xmx_bf16", l)] if start < k < i and ch[k][3] == 33]
            mats = [k for k in by[("matvec_ks", l)] if start < k < i]
            if len(rb) != 1 or len(mats) != 2:
                counters["head_shape"] += 1
            rbf = rb[0] if rb else start
            sg = mats[0] if mats else i
            su = mats[1] if len(mats) > 1 else i
            if start < rbf < sg < su < i < swi:
                order_ok += 1
            else:
                order_bad += 1
            if c and c[0] == swi + 1:
                sw_to_split += 1
            if c:
                split_layers += 1
                per["cex"][l].append(ch[c[0]][1])
                for k in range(swi + 1, c[0]):
                    extra_to_split[ch[k][0]] += 1
            else:
                no_split_layers += 1
            for k in range(start + 1, boundary):
                if ch[k][0] == "gpu.gap":
                    gap_count_before_rg += 1
                    gap_sum_before_rg += ch[k][1]
                    per["seg_gap"][l].append(ch[k][1])
            per["rbf"][l].append(ch[rbf][1])
            per["sg"][l].append(ch[sg][1])
            per["su"][l].append(ch[su][1])
            per["rg"][l].append(ch[i][1])
            per["sw"][l].append(ch[swi][1])
            md = [k for k in by[("moe_down_g", l)] if k > j]
            w = None
            if md:
                for k in range(md[0] + 1, len(ch)):
                    if ch[k][0] == "gpu.gap":
                        w = ch[k][1]
                        break
            if w is not None:
                per["win"][l].append(w)
                w_sum += w
                win_n += 1
            a = ch[i][1] + ch[swi][1]
            b = ch[sg][1] + ch[su][1] + ch[swi][1]
            seg_gap = sum(ch[k][1] for k in range(start + 1, boundary) if ch[k][0] == "gpu.gap")

            def iv(k):
                return (ch[k][4], ch[k][4] + ch[k][1])

            def ovl(p, q):
                return min(p[1], q[1]) - max(p[0], q[0])

            g1_span = max(iv(rbf)[1], iv(sg)[1], iv(su)[1]) - min(iv(rbf)[0], iv(sg)[0], iv(su)[0])
            g1_max = max(ch[rbf][1], ch[sg][1], ch[su][1])
            g2_span = max(iv(i)[1], iv(swi)[1]) - min(iv(i)[0], iv(swi)[0])
            g2_max = max(ch[i][1], ch[swi][1])
            g1_ov = max(ovl(iv(rbf), iv(sg)), ovl(iv(rbf), iv(su)), ovl(iv(sg), iv(su)))
            g2_ov = ovl(iv(i), iv(swi))
            obs_cur = max(iv(i)[1], iv(swi)[1]) - min(iv(rbf)[0], iv(sg)[0], iv(su)[0])
            proposed = ch[rbf][1] + ch[i][1]
            obs_adv = obs_cur - proposed
            struct_adv = g1_max + g2_max - proposed
            if g1_ov > 0:
                layers_g1_overlap += 1
            if g2_ov > 0:
                layers_g2_overlap += 1
            if ch[rbf][1] >= g1_max:
                layers_g1_max_router += 1
            if ch[i][1] >= g2_max:
                layers_g2_max_rg += 1
            per["g1span"][l].append(g1_span)
            per["g1max"][l].append(g1_max)
            per["g2span"][l].append(g2_span)
            per["g2max"][l].append(g2_max)
            if c:
                a_sum += a
                b_sum += b
                ag_sum += a + seg_gap
                bg_sum += b + seg_gap
                oa_sum += obs_adv
                sa_sum += struct_adv
                per["obs_adv"][l].append(obs_adv)
                per["struct_adv"][l].append(struct_adv)
            if w is not None:
                if w >= a:
                    win_ge_a += 1
                if w >= b:
                    win_ge_b += 1
            n_layers += 1
        if n_layers:
            step_a.append(a_sum)
            step_b.append(b_sum)
            step_ag.append(ag_sum)
            step_bg.append(bg_sum)
            step_oa.append(oa_sum)
            step_sa.append(sa_sum)
            step_win.append(w_sum)
            step_parts.append(len(cex) + 1)
            step_x.append(sum(d for n, d, l, a1, st in ch if n == "gpu.gap"))
        return True

    with open(args.profile, "rb") as f:
        for raw in f:
            if SPAN not in raw:
                continue
            e = json.loads(raw)
            name = e["name"]
            if name == "decode.split":
                for pid, pa0, pa1 in list(pending):
                    ch = buf.pop(pid, None)
                    if ch:
                        process(ch)
                        split_a0[pa0] += 1
                        split_a1[pa1] += 1
                        pending.remove((pid, pa0, pa1))
                ch = buf.pop(e["id"], None)
                if ch:
                    process(ch)
                    split_a0[e["args"].get("a0")] += 1
                    split_a1[e["args"].get("a1")] += 1
                else:
                    pending.append((e["id"], e["args"].get("a0"), e["args"].get("a1")))
                if args.max_steps and len(step_parts) >= args.max_steps:
                    break
                continue
            parent = e.get("parent", 0)
            if parent == 0:
                continue
            cat = e.get("cat")
            if cat not in ("kernel", "gpu.gap", "cpu.expert"):
                continue
            ar = e.get("args") or {}
            lay = ar.get("a0") if cat == "kernel" else (ar.get("a1") if cat == "gpu.gap" else None)
            buf[parent].append((name, e["dur_ns"], lay, ar.get("a1"), e["start_ns"]))

    for pid, pa0, pa1 in pending:
        ch = buf.pop(pid, None)
        if ch:
            process(ch)

    def pooled(k):
        out = []
        for l in per[k]:
            out.extend(per[k][l])
        return out

    print(f"profile: {args.profile}")
    print(f"decode.split with router_group: {len(step_parts)}  router_group spans: {step_rg}")
    print(f"decode.split args a0: {dict(split_a0)}  a1: {dict(split_a1)}")
    print(f"routers per step: min {min(step_layer_counts) if step_layer_counts else 0} "
          f"p50 {pct(step_layer_counts, .5):.0f} max {max(step_layer_counts) if step_layer_counts else 0}")
    print(f"cpu.expert per step: mean {sum(step_cex) / max(1, len(step_cex)):.2f} "
          f"p50 {pct(step_cex, .5):.0f} min {min(step_cex) if step_cex else 0} max {max(step_cex) if step_cex else 0}")
    print(f"parts per step (cpu.expert + 1): mean {sum(step_parts) / max(1, len(step_parts)):.2f} "
          f"p50 {pct(step_parts, .5):.0f}")
    print(f"split layers: {split_layers}  layers without cpu.expert: {no_split_layers}")
    print(f"same-device overlap: group1 {layers_g1_overlap}/{order_ok} layers, "
          f"group2 {layers_g2_overlap}/{order_ok} layers")
    print(f"group max is router {layers_g1_max_router}/{order_ok}, "
          f"router_group {layers_g2_max_rg}/{order_ok}")
    print(f"order hc_up < router < sh_gate < sh_up < router_group < swiglu: {order_ok} ok, {order_bad} bad")
    print(f"cpu.expert immediately after swiglu: {sw_to_split}")
    print(f"kernels between swiglu and split: {dict(extra_to_split)}")
    print(f"anomalies: {dict(counters)}")
    print(f"gaps in the hc_up..split segment: count {gap_count_before_rg} total {gap_sum_before_rg / 1e3:.1f} us")
    print()
    print("| item | count | mean us | p50 us | p90 us | max us |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for k, label in (("rbf", "router bf16mv"), ("sg", "sh_gate"), ("su", "sh_up"),
                     ("rg", "router_group"), ("sw", "swiglu_a8"),
                     ("cex", "cpu.expert"),
                     ("seg_gap", "gaps in segment"), ("win", "gap after moe_down_g"),
                     ("g1span", "group1 span"), ("g1max", "group1 max"),
                     ("g2span", "group2 span"), ("g2max", "group2 max"),
                     ("obs_adv", "observed advance"), ("struct_adv", "group-max advance")):
        print(qtable(label, pooled(k)))
    print()
    print("| per-step sum | count | mean us | p50 us | p90 us | max us |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for xs, label in ((step_a, "A router_group+swiglu"), (step_ag, "A + segment gaps"),
                      (step_b, "B sh_gate+sh_up+swiglu"), (step_bg, "B + segment gaps"),
                      (step_oa, "observed advance (serial profile)"),
                      (step_sa, "group-max advance (together, production)"),
                      (step_win, "gap after moe_down_g"), (step_x, "all gpu.gap")):
        print(qtable(label, xs))
    print()
    n = max(1, len(step_a))
    print(f"A ms/step mean {sum(step_a) / n / 1e6:.3f}  p50 {pct(step_a, .5) / 1e6:.3f}")
    print(f"A+gaps ms/step mean {sum(step_ag) / n / 1e6:.3f}  p50 {pct(step_ag, .5) / 1e6:.3f}")
    print(f"B ms/step mean {sum(step_b) / n / 1e6:.3f}  p50 {pct(step_b, .5) / 1e6:.3f}")
    print(f"B+gaps ms/step mean {sum(step_bg) / n / 1e6:.3f}  p50 {pct(step_bg, .5) / 1e6:.3f}")
    print(f"observed advance ms/step mean {sum(step_oa) / n / 1e6:.3f}  p50 {pct(step_oa, .5) / 1e6:.3f}")
    print(f"group-max advance ms/step mean {sum(step_sa) / n / 1e6:.3f}  p50 {pct(step_sa, .5) / 1e6:.3f}")
    print(f"observed advance per split layer mean {sum(step_oa) / max(1, split_layers) / 1e3:.1f} us  "
          f"group-max per split layer mean {sum(step_sa) / max(1, split_layers) / 1e3:.1f} us")
    print(f"A per split layer mean {sum(step_a) / max(1, split_layers) / 1e3:.1f} us  "
          f"B per split layer mean {sum(step_b) / max(1, split_layers) / 1e3:.1f} us")
    print(f"window ms/step mean {sum(step_win) / n / 1e6:.3f}  p50 {pct(step_win, .5) / 1e6:.3f}")
    print(f"window >= A: {win_ge_a}/{win_n} ({100.0 * win_ge_a / max(1, win_n):.2f}%)  "
          f">= B: {win_ge_b}/{win_n} ({100.0 * win_ge_b / max(1, win_n):.2f}%)")
    print()
    print("| layer | rg us | sw us | sh_gate us | sh_up us | window us |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for l in sorted(per["rg"]):
        def m(k):
            return sum(per[k][l]) / max(1, len(per[k][l]))
        print(f"| {l} | {m('rg'):.1f} | {m('sw'):.1f} | {m('sg'):.1f} | {m('su'):.1f} | {m('win'):.1f} |")


if __name__ == "__main__":
    main()
