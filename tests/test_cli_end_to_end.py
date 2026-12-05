import csv
import json
from pathlib import Path

from bondengine.cli import main


def test_run_end_to_end(tmp_path: Path):
    rc = main(["run", "--n", "600", "--seed", "99", "--out", str(tmp_path), "--parity-sample", "200", "--malformed-every", "50"])
    assert rc == 0
    report = json.loads((tmp_path / "report.json").read_text())
    assert all(c["passed"] for c in report["checks"])
    rows = list(csv.DictReader((tmp_path / "results.csv").open()))
    assert len(rows) == 600 - report["rejected_lines"]
    statuses = {r["status"].split(":")[0] for r in rows}
    assert statuses <= {"OK", "NO_SOLUTION", "REJECTED"}


def test_out_of_sample_seed_is_different(tmp_path: Path):
    a, b = tmp_path / "a", tmp_path / "b"
    main(["run", "--n", "200", "--seed", "1", "--out", str(a), "--parity-sample", "50"])
    main(["run", "--n", "200", "--seed", "2", "--out", str(b), "--parity-sample", "50"])
    assert json.loads((a / "report.json").read_text())["result_sha256"] != json.loads((b / "report.json").read_text())["result_sha256"]


def test_price_command(tmp_path: Path, capsys):
    bond = {"bond_id": "G1", "issue_date": "2020-01-15", "maturity_date": "2030-01-15", "coupon_rate": 0.0718,
            "frequency": 2, "day_count": "30/360 BOND", "calendar": "IN"}
    p = tmp_path / "b.json"
    p.write_text(json.dumps(bond))
    assert main(["price", "--bond", str(p), "--settlement", "2026-12-04", "--ytm", "0.0675",
                 "--curve", "data/market/curve_quotes.csv", "--krd"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["clean_price"] > 100 and len(out["key_rate_durations"]) == 11
