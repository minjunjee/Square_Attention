"""Hashes reported for specific notebooks by their builders."""
import re

def self_checked_versions(row):
    title = row.get("title", "")
    detail = row.get("detail", "")
    checked = re.search(r"자가 점검(?:을)?\s*(?:OK|통과|마쳤)", title)
    if not checked and not (row.get("kind") == "verify" and row.get("status", "").lower() == "pass"):
        return []
    period = row.get("exp", "")
    if re.fullmatch(r"\d+\.\d+", period):
        evidence = re.search(r"새 sha256:\s*([^.]+)", detail, re.I)
        if evidence:
            return [(period + "_" + suffix, digest[:8]) for suffix, digest in
                    re.findall(r"(?:^|,\s*)([A-Z])\s+([0-9a-f]{8,64})\b", evidence.group(1))]
    if re.fullmatch(r"\d+\.\d+_[A-Z](?:[a-z][a-zA-Z0-9_]*)?",period):
        from pathlib import Path
        import hashlib
        cited = set(re.findall(r"\b[0-9a-f]{8,64}\b",row.get("ref","")))
        verified = set()
        if cited:
            files = [*Path("drafts").glob(period+" *.ipynb"),*Path("code",period.split("_")[0]).glob(period+" *.ipynb")]
            for path in files:
                digest=hashlib.sha256(path.read_bytes()).hexdigest()
                if any(digest.startswith(prefix) for prefix in cited):
                    verified.add((period,digest[:8]))
        if re.fullmatch(r"\d+\.\d+_[A-Z]",period):
            for digest in re.findall(r"(?:sha(?:256)?(?:[:= ]+)|노트북 v[0-9.]+ \()([0-9a-f]{8,64})\b",title+" "+detail,re.I):
                verified.add((period,digest[:8]))
        return sorted(verified)
    return []
