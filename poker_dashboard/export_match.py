from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="将 Agent JSONL 打包给本地回放面板")
    parser.add_argument("--input", default="agent_runs/dashboard_match.jsonl")
    parser.add_argument("--summary", default="agent_runs/dashboard_match.summary.json")
    parser.add_argument("--output", default="poker_dashboard/match-data.js")
    args = parser.parse_args()

    hands = [
        json.loads(line)
        for line in Path(args.input).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    summary_path = Path(args.summary)
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    payload = {"hands": hands, "summary": summary, "source": args.input}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "window.POKER_DASHBOARD_DATA = "
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        + ";\n",
        encoding="utf-8",
    )
    print(f"已导出 {len(hands)} 手牌 -> {output.resolve()}")


if __name__ == "__main__":
    main()
