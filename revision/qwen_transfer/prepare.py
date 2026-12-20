"""Convert the pinned MMLU-Pro validation file in original row order."""

from pathlib import Path
import hashlib, json
import pyarrow.parquet as pq

p = Path("val.parquet")
if (
    hashlib.sha256(p.read_bytes()).hexdigest()
    != "139423c23722e480c807ac4a191409a710cfce4eba744c1d641cf88e730e2078"
):
    raise ValueError("Wrong validation snapshot")
data = pq.read_table(p).to_pylist()
assert len(data) == 70 and all(len(x["options"]) == 10 for x in data)
Path("questions.json").write_text(
    json.dumps(
        [
            dict(
                q=x["question"],
                choices=x["options"],
                answer=x["answer_index"],
                qid=x["question_id"],
            )
            for x in data
        ]
    )
)
