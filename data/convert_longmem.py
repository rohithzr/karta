#!/usr/bin/env python3
"""Convert LongMemEval dataset to JSON for Rust consumption.

LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory (ICLR 2025)
Paper: https://arxiv.org/abs/2410.10813
Dataset: https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned
GitHub: https://github.com/xiaowu0162/LongMemEval

Supports three splits:
  - oracle: Only evidence sessions per question (~2-5 sessions, fastest for dev)
  - S: ~40 sessions (~115k tokens) per question
  - M: ~500 sessions (~1.5M tokens) per question

Usage:
    # Oracle split (default)
    python3 data/convert_longmem.py data/longmemeval_oracle_raw.json data/longmemeval-oracle.json

    # S split
    python3 data/convert_longmem.py data/longmemeval_s_raw.json data/longmemeval-s.json

    # M split
    python3 data/convert_longmem.py data/longmemeval_m_raw.json data/longmemeval-m.json
"""

import json
import sys


def extract_messages(sessions, dates, session_ids):
    """Extract ALL messages (user + assistant) from sessions.

    Both user and assistant messages are important for memory systems:
    - User messages contain questions, preferences, and context
    - Assistant messages contain answers, recommendations, and facts
      that the system should be able to recall later
    """
    messages = []
    for si, session in enumerate(sessions):
        date = dates[si] if si < len(dates) else ""
        sid = session_ids[si] if si < len(session_ids) else f"s{si}"

        if isinstance(session, list):
            for ti, turn in enumerate(session):
                if isinstance(turn, dict):
                    role = turn.get("role", "")
                    content = turn.get("content", "")
                    if content.strip():
                        messages.append({
                            "role": role,
                            "content": content,
                            "date": date,
                            "session_id": str(sid),
                            "turn_index": ti,
                        })
                elif isinstance(turn, str) and turn.strip():
                    messages.append({
                        "role": "user",
                        "content": turn,
                        "date": date,
                        "session_id": str(sid),
                        "turn_index": ti,
                    })
        elif isinstance(session, str) and session.strip():
            # Some entries have sessions as plain text
            messages.append({
                "role": "user",
                "content": session,
                "date": date,
                "session_id": str(sid),
                "turn_index": 0,
            })

    return messages


def detect_split(entries):
    """Detect which split this is based on average session count."""
    avg_sessions = sum(
        len(e.get("haystack_sessions", [])) for e in entries
    ) / max(len(entries), 1)

    if avg_sessions < 10:
        return "oracle"
    elif avg_sessions < 100:
        return "S"
    else:
        return "M"


def main():
    input_file = sys.argv[1] if len(sys.argv) > 1 else "data/longmemeval_oracle_raw.json"
    output_file = sys.argv[2] if len(sys.argv) > 2 else "data/longmemeval-oracle.json"

    print(f"Reading {input_file}...")
    with open(input_file) as f:
        entries = json.load(f)

    split = detect_split(entries)
    print(f"Detected split: {split} ({len(entries)} questions)")

    questions = []
    type_counts = {}
    total_user_msgs = 0
    total_asst_msgs = 0

    for entry in entries:
        qtype = entry.get("question_type", "unknown")
        type_counts[qtype] = type_counts.get(qtype, 0) + 1

        # Extract ALL messages from all sessions
        sessions = entry.get("haystack_sessions", [])
        dates = entry.get("haystack_dates", [])
        session_ids = entry.get("haystack_session_ids", [])

        all_messages = extract_messages(sessions, dates, session_ids)
        total_user_msgs += sum(1 for m in all_messages if m["role"] == "user")
        total_asst_msgs += sum(1 for m in all_messages if m["role"] == "assistant")

        questions.append({
            "question_id": entry.get("question_id", ""),
            "question_type": qtype,
            "question": entry.get("question", ""),
            "answer": entry.get("answer", ""),
            "question_date": entry.get("question_date", ""),
            "messages": all_messages,
            "num_sessions": len(sessions),
        })

    output = {
        "benchmark": "longmemeval",
        "split": split,
        "total_questions": len(questions),
        "questions": questions,
    }

    print(f"\nWriting {output_file}...")
    print(f"  Questions:       {len(questions)}")
    print(f"  User messages:   {total_user_msgs}")
    print(f"  Asst messages:   {total_asst_msgs}")
    print(f"  Total messages:  {total_user_msgs + total_asst_msgs}")
    print(f"  Types: {json.dumps(type_counts, indent=2)}")
    avg_msgs = (total_user_msgs + total_asst_msgs) / max(len(questions), 1)
    print(f"  Avg msgs/question: {avg_msgs:.1f}")

    with open(output_file, "w") as f:
        json.dump(output, f, indent=2, default=str)

    print("Done.")


if __name__ == "__main__":
    main()
