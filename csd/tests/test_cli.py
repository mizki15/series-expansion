import json, subprocess, sys, pathlib

def run(*args):
    return subprocess.run([sys.executable, "-m", "csd.cli", *args], capture_output=True, text=True,
                          cwd=pathlib.Path(__file__).parents[1], env={"PYTHONPATH": "src"})

def test_evaluate_and_verify(tmp_path):
    out = tmp_path / "c.json"
    r = run("evaluate", "--constant", "zeta3", "--degree", "2", "--digits", "40", "--out", str(out))
    assert r.returncode == 0, r.stderr
    assert "1.2020569031595942853997381615114499907" in r.stdout
    r = run("verify", "--certificate", str(out))
    assert r.returncode == 0 and "VERIFIED" in r.stdout
    c = json.loads(out.read_text()); c["q_upper"] = "1/100"; out.write_text(json.dumps(c))
    assert run("verify", "--certificate", str(out)).returncode == 3

def test_bad_input_exit_code():
    assert run("evaluate", "--constant", "nope", "--digits", "10").returncode == 2
