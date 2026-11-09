"""Pretty-prints trace events in the terminal, live (as they happen) or when replaying a trace file."""
import json

DIM, BOLD, RED, GREEN, YELLOW, CYAN, MAGENTA, RESET = (
    "\033[2m", "\033[1m", "\033[31m", "\033[32m", "\033[33m", "\033[36m", "\033[35m", "\033[0m")
RISK_COLOUR = {"likely_scam": RED, "unsure": YELLOW, "likely_genuine": GREEN}


def _short(obj, n=160) -> str:
    s = json.dumps(obj, ensure_ascii=False) if not isinstance(obj, str) else obj
    s = s.replace("\n", " ")
    return s if len(s) <= n else s[:n] + "…"


def print_event(event: dict, full: bool = False) -> None:
    t, kind, d = event["t"], event["type"], event["data"]
    n = 10_000 if full else 160
    stamp = f"{DIM}{t:6.1f}s{RESET}"

    if kind == "run_start":
        print(f"\n{BOLD}▶ {event['run_id']}{RESET}  {DIM}model={d['config']['model']} "
              f"reviewer={d['config']['use_reviewer']} guardrails={d['config']['use_guardrails']}{RESET}")
    elif kind == "guardrail":
        print(f"{stamp} 🛡️  clues: links={d['urls']} phones={d['phones']} emails={d['emails']}"
              + (f" masked={d['masked']}" if d.get("masked") else ""))
        for note in d.get("notes", []):
            print(f"{stamp} 🛡️  {MAGENTA}[{note['id']}]{RESET} {_short(note['text'], n)}")
    elif kind == "llm_call":
        role = d.get("role")
        if role == "investigator":
            thought = (d.get("thought") or "").strip()
            asked = ", ".join(d.get("requested") or []) or "(no tool call)"
            forced = f" {YELLOW}[forced to finish]{RESET}" if d.get("forced_submit") else ""
            print(f"{stamp} 🧠 step {d.get('step')}: {CYAN}{asked}{RESET}{forced}"
                  + (f"  {DIM}“{_short(thought, n)}”{RESET}" if thought else ""))
        elif role == "investigator_json_fallback":
            ok = f"{GREEN}parsed{RESET}" if d.get("parsed") else f"{RED}could not parse{RESET}"
            print(f"{stamp} 🧠 model wrote text instead of calling submit_verdict → asked for JSON: {ok}")
        elif role == "reviewer":
            print(f"{stamp} 🧐 reviewer LLM replied {DIM}{_short(d.get('raw'), n)}{RESET}")
        elif role in ("baseline_s1", "baseline_s2"):
            ok = f"{GREEN}parsed{RESET}" if d.get("parsed") else f"{YELLOW}unparsed{RESET}"
            print(f"{stamp} 🧠 {role} verdict synthesis: {ok}")
        elif role in ("baseline_s1_json_fallback", "baseline_s2_json_fallback"):
            ok = f"{GREEN}parsed{RESET}" if d.get("parsed") else f"{RED}could not parse{RESET}"
            print(f"{stamp} 🧠 {role} fallback JSON: {ok}")
    elif kind == "tool_call":
        label = d["id"] or "--"
        cached = f" {DIM}(cached, free){RESET}" if d.get("cached") else ""
        colour = GREEN if d["result"].get("ok") else RED
        print(f"{stamp} 🔧 {BOLD}[{label}] {d['name']}{RESET}({_short(d['args'], 80)}){cached}  "
              f"{DIM}budget left: {d['budget_left']}{RESET}")
        print(f"{' ' * 10}{colour}→ {_short(d['result'], n)}{RESET}")
    elif kind == "review":
        if d["approved"]:
            print(f"{stamp} 🧐 {GREEN}reviewer approved{RESET} {DIM}({d['layer']} check){RESET}")
        else:
            print(f"{stamp} 🧐 {RED}reviewer sent it back{RESET} {DIM}({d['layer']} check){RESET}")
            for issue in d["issues"]:
                print(f"{' ' * 10}{RED}• {_short(issue, n)}{RESET}")
    elif kind == "error":
        print(f"{stamp} ❌ {RED}{d.get('where')}: {d.get('error')}{RESET}")
    elif kind == "final":
        print_verdict(d)


def print_verdict(d: dict) -> None:
    v = d["verdict"]
    colour = RISK_COLOUR.get(v["risk"], "")
    print(f"\n{colour}{BOLD}=== {v['risk'].upper().replace('_', ' ')} ==={RESET}")
    for f in v["findings"]:
        print(f"  • {f['claim']}  {DIM}{f['evidence']}{RESET}")
    if v["could_not_check"]:
        print(f"  {BOLD}Could not check:{RESET}")
        for c in v["could_not_check"]:
            print(f"    - {c}")
    print(f"  {BOLD}What to do:{RESET}")
    for s in v["next_steps"]:
        print(f"    - {s}")
    review = {None: "off", True: "approved", False: "not approved"}[d.get("review_approved")]
    print(f"{DIM}  {d['tool_calls']} tool calls · {d['llm_calls']} LLM calls · "
          f"{d['prompt_tokens'] + d['completion_tokens']} tokens · {d['latency_s']}s · "
          f"reviewer {review} · verdict via {d.get('verdict_via')}{RESET}")
