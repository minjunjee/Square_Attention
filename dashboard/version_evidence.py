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
        # Older builder records put the notebook in ref and its hash first in detail.
        ref_path = Path(row.get("ref") or "")
        companion = re.fullmatch(r"(\d+\.\d+_[A-Z][a-z][A-Za-z0-9_]*) .+\.ipynb", ref_path.name)
        prefix = re.match(r"^([0-9a-f]{8,64})(?=[.\s]|$)", detail)
        if (companion and prefix and companion[1].startswith(period) and
                ref_path.parent == Path("code", period.split("_")[0]) and
                re.search(r"(?<!\w)" + re.escape(companion[1]) + r"(?!\w)", title) and
                ref_path.is_file()):
            digest = hashlib.sha256(ref_path.read_bytes()).hexdigest()
            if digest.startswith(prefix[1]):
                verified.add((companion[1], digest[:8]))
        if cited:
            ref=row.get("ref","")
            names={period}
            # A builder can log a companion against the main candidate. Accept the precise
            # companion path only when its own on-disk notebook matches the recorded digest.
            for referenced in re.findall(r"(?:^|[ /])((?:\d+\.)+\d+_[A-Z][a-z][A-Za-z0-9_]*) (?=[^\n]*?[.]ipynb)",ref):
                if referenced.startswith(period) and re.fullmatch(r"\d+\.\d+_[A-Z]",period):
                    names.add(referenced)
            for name in names:
                files=[*Path("drafts").glob(name+" *.ipynb"),*Path("code",name.split("_")[0]).glob(name+" *.ipynb")]
                for path in files:
                    digest=hashlib.sha256(path.read_bytes()).hexdigest()
                    if any(digest.startswith(prefix) for prefix in cited):
                        verified.add((name,digest[:8]))
        if re.fullmatch(r"\d+\.\d+_[A-Z]",period):
            for digest in re.findall(r"(?:sha(?:256)?(?:[:= ]+)|노트북 v[0-9.]+ \()([0-9a-f]{8,64})\b",title+" "+detail,re.I):
                verified.add((period,digest[:8]))
        return sorted(verified)
    return []
