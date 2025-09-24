
from pathlib import Path
import json

def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def write_json(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2), encoding='utf-8')
