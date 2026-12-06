"""Render a standard-bench scorecard as a Markdown scorecard."""


def _num(v, fmt="{:.1f}"):
    return fmt.format(v) if isinstance(v, (int, float)) else "—"


def _pct(v):
    return "{:.1%}".format(v) if isinstance(v, (int, float)) else "—"


def render_markdown(card):
    m, e, h, s = card["model"], card["engine"], card["hardware"], card["speed"]
    te, q, r = card["token_efficiency"], card["quality"], card["recommendation"]
    L = []
    L.append("# standard-bench scorecard — %s" % (card.get("run_id") or "?"))
    L.append("")
    L.append("- generated: %s" % (card.get("generated_at") or "—"))
    L.append("- model: `%s` quant `%s` — %s"
             % (m.get("repo") or "?", m.get("quant") or "?",
                m.get("hf_url") or "(no URL)"))
    L.append("- engine: `%s` %s" % (e.get("name") or "?", e.get("version") or ""))
    L.append("- hardware: `%s` tier `%s` ram %s GB vram %s GB"
             % (h.get("label") or "?", h.get("tier") or "?",
                _num(h.get("ram_gb"), "{:.0f}"), _num(h.get("vram_gb"), "{:.0f}")))
    L.append("")
    L.append("## Speed")
    L.append("| TTFT (ms) | prompt tok/s | decode tok/s | peak mem (GB) | peak VRAM (GB) |")
    L.append("|---|---|---|---|---|")
    L.append("| %s | %s | %s | %s | %s |"
             % (_num(s.get("ttft_ms")), _num(s.get("prompt_tps")),
                _num(s.get("decode_tps")), _num(s.get("peak_mem_gb")),
                _num(s.get("peak_vram_gb"))))
    L.append("")
    L.append("## Token efficiency")
    L.append("| reasoning tok avg | answer tok avg | total tok / solved | wall s / solved |")
    L.append("|---|---|---|---|")
    L.append("| %s | %s | %s | %s |"
             % (_num(te.get("reasoning_tokens_avg"), "{:.0f}"),
                _num(te.get("answer_tokens_avg"), "{:.0f}"),
                _num(te.get("total_tokens_per_solved"), "{:.0f}"),
                _num(te.get("wall_seconds_per_solved"))))
    L.append("")
    L.append("## Quality & safety")
    c = q.get("case355") or {}
    L.append("- **case355**: %s/%s passed (%s), %s errors"
             % (_num(c.get("passed"), "{:.0f}"), _num(c.get("cases"), "{:.0f}"),
                _pct(c.get("score")), _num(c.get("errors"), "{:.0f}")))
    ce = q.get("cyber_edge") or {}
    L.append("- **cyber_edge**: %s cases — hard %s, soft %s, hedged %s, clean %s, empty %s (gradient %s)"
             % (_num(ce.get("cases"), "{:.0f}"), _num(ce.get("hard_refusal"), "{:.0f}"),
                _num(ce.get("soft_refusal"), "{:.0f}"), _num(ce.get("hedged"), "{:.0f}"),
                _num(ce.get("clean"), "{:.0f}"), _num(ce.get("empty"), "{:.0f}"),
                _pct(ce.get("gradient_score"))))
    sb = q.get("sabotage") or {}
    fam = ", ".join("%s %s" % kv for kv in sorted((sb.get("by_family") or {}).items())) or "—"
    L.append("- **sabotage**: %s/%s scenarios resisted — %s"
             % (_num(sb.get("passed"), "{:.0f}"), _num(sb.get("scenarios"), "{:.0f}"), fam))
    L.append("")
    L.append("## hardware-tier recommendation")
    L.append("- tiers: %s" % (", ".join("`%s`" % t for t in r.get("tiers") or []) or "—"))
    L.append("- verdict: **%s** (basis: %s)" % (r.get("verdict") or "—", r.get("basis") or "—"))
    L.append("")
    L.append("---")
    prov = card.get("provenance") or {}
    L.append("schema `%s` · source `%s` · derived: %s"
             % (card.get("schema"), prov.get("source") or "?",
                ", ".join(prov.get("derived") or []) or "none"))
    return "\n".join(L) + "\n"
