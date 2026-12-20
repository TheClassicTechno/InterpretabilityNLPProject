import sys, hashlib, json, random
from pathlib import Path
import pyarrow.parquet as pq


def select(val, test):
    assert (
        hashlib.sha256(test.read_bytes()).hexdigest()
        == "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8"
    )
    orig = pq.read_table(val).to_pylist()
    assert [x["question"] for x in orig] == [
        x["q"] for x in json.loads((val.parent / "questions.json").read_text())
    ]
    rng = random.Random(20261220)
    subjects = ["history", "math", "psychology"]
    train = rng.sample(
        [i for i, r in enumerate(orig) if r["category"] not in subjects], 20
    )

    def norm(s):
        return " ".join(s.lower().split())

    seen = {norm(x["question"]) for x in orig}
    candidates = pq.read_table(test).to_pylist()
    rng.shuffle(candidates)
    fresh = []
    for subj in subjects:
        n = 0
        for r in candidates:
            if (
                r["category"] != subj
                or len(r["options"]) != 10
                or norm(r["question"]) in seen
            ):
                continue
            fresh.append(
                dict(
                    q=r["question"],
                    choices=r["options"],
                    answer=r["answer_index"],
                    qid=r["question_id"],
                    subject=subj,
                )
            )
            seen.add(norm(r["question"]))
            n += 1
            if n == 10:
                break
        assert n == 10
    return dict(train=train, fresh=fresh)


if __name__ == "__main__":
    Path(sys.argv[3]).write_text(
        json.dumps(select(Path(sys.argv[1]), Path(sys.argv[2])))
    )
