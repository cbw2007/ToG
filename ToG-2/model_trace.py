import json
import time
from pathlib import Path
from tempfile import mkdtemp


class ModelTrace:
    def __init__(self, log_dir):
        root = Path(log_dir).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        self.directory = Path(mkdtemp(prefix="tog-model-calls-", dir=root))
        self.sequence = 0

    def record(self, kind, started, request, **details):
        self.sequence += 1
        path = self.directory / f"{self.sequence:06d}-{kind}.json"
        event = {
            "kind": kind,
            "timestamp": time.time(),
            "elapsed_ms": round((time.monotonic() - started) * 1000, 1),
            "request": request,
            **details,
        }
        pending = path.with_suffix(".tmp")
        pending.write_text(json.dumps(event, ensure_ascii=False, indent=2), encoding="utf-8")
        pending.replace(path)
