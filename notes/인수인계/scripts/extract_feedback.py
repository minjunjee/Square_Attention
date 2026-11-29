#!/usr/bin/env python3
"""Rebuild notes/사용자 피드백 원문.md from the main session transcript, verbatim.

Two kinds of user messages are taken:
  1. messages typed between turns (type=user records whose content is the user's own text);
  2. messages typed while the assistant was working: stored as attachment records of type "queued_command" with
     origin kind "human" (the same text is shown to the model inside tool results after the line
     "The user sent a new message while you were working:"). Session-continuation summaries are not user messages.
  The same text twice (a queued message later delivered as a normal one) is kept once, at its first time.
Usage: extract_feedback.py <transcript.jsonl> <out.md>
"""
import json, sys
from datetime import datetime, timedelta, timezone

KST = timezone(timedelta(hours=9))
MARK = "The user sent a new message while you were working:\n"
ENDS = ("\n\nThis is how Claude Code", "\n</system-reminder>", "\n\n<system-reminder>", "\n\nIMPORTANT: After completing your current task")
SKIP = ("<task-notification>", "<command-", "<local-command", "<system-reminder>", "Caveat:", "[Request interrupted", "<bash-", "<user-memory-input>")


def kst(ts):
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(KST)


def texts_of(content):
    if isinstance(content, str):
        return [content]
    out = []
    for b in content or []:
        if isinstance(b, dict) and b.get("type") == "text":
            out.append(b.get("text", ""))
    return out


def midturn(text):
    found, i = [], 0
    while True:
        j = text.find(MARK, i)
        if j < 0:
            return found
        k = j + len(MARK)
        ends = [e for e in (text.find(m, k) for m in ENDS) if e >= 0]
        found.append(text[k:min(ends) if ends else len(text)].strip())
        i = k


def main(src, dst):
    msgs, seen_mid = [], set()
    for line in open(src, encoding="utf-8"):
        try:
            o = json.loads(line)
        except Exception:
            continue
        if o.get("type") == "attachment" and o.get("timestamp"):
            a = o.get("attachment") or {}
            if a.get("type") == "queued_command" and (a.get("origin") or {}).get("kind") == "human":
                pr = a.get("prompt")
                tx = pr.strip() if isinstance(pr, str) else "\n\n".join(x.strip() for x in texts_of(pr) if x.strip())
                imgs = 0 if isinstance(pr, str) else sum(1 for b in pr or [] if isinstance(b, dict) and b.get("type") == "image")
                tx = "\n\n".join([tx] * bool(tx) + ["[이미지]"] * imgs)
                if tx and not tx.startswith(SKIP):
                    msgs.append((kst(o["timestamp"]), tx, True))
            continue
        if o.get("type") != "user" or o.get("isMeta") or o.get("isCompactSummary") or not o.get("timestamp"):
            continue
        t, c = kst(o["timestamp"]), o.get("message", {}).get("content")
        if isinstance(c, str):
            if not c.strip().startswith(SKIP + ("This session is being continued",)):
                msgs.append((t, c.strip(), False))
            continue
        own, imgs = [], 0
        for b in c or []:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "text" and not b.get("text", "").strip().startswith(SKIP):
                own.append(b["text"].strip())
            elif b.get("type") == "image":
                imgs += 1
        if own or imgs:
            msgs.append((t, "\n\n".join(own + ["[이미지]"] * imgs), False))
    msgs.sort(key=lambda x: x[0])
    uniq = []
    for t, m, mid in msgs:                                   # one text once: a queued message may come back as a normal one
        if m not in seen_mid:
            seen_mid.add(m)
            uniq.append((t, m, mid))
    msgs = uniq
    head = ("# 사용자 피드백 원문\n\n대화 기록 파일에서 사용자 메시지를 손대지 않고 그대로 뽑은 것이다. 요약하지 않는다. "
            "`scratchpad/ops/extract_feedback.py`가 다시 만들며, 15분 독립 점검은 이 원문 한 줄 한 줄과 지금 상태를 대조한다. "
            "시각은 한국 시각이다. 턴 사이에 보낸 메시지와, 작업하는 도중에 보낸 메시지(제목에 \"작업 중\"이라고 적음)를 모두 담는다.\n")
    out = [head]
    for i, (t, m, mid) in enumerate(msgs, 1):
        out.append(f"\n## {i}. {t:%m-%d %H:%M}{' · 작업 중' if mid else ''}\n\n{m}\n")
    open(dst, "w", encoding="utf-8").write("".join(out))
    print(f"{len(msgs)} messages ({sum(1 for x in msgs if x[2])} sent while working), last {msgs[-1][0]:%m-%d %H:%M}" if msgs else "0 messages")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
