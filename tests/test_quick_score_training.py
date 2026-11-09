"""quick_score training from the web app: settings, the cluster job, uploads, TF-IDF runs, scoring and going live."""
import csv
import io
import json
import time

import pytest
from fastapi.testclient import TestClient

from cluster.client import BertParams, ClusterError, TfidfParams
from cluster.dataset import classifier_overlap, prepare_classifier_dataset
from cluster.quick_score_train import (class_weights, eval_result, f1_for_scam, group_split, load_rows, qs_metrics_row,
                                       template_groups)
from scripts import prepare_quick_score_data as prep
from tests.test_cluster import ROOT, FakeCluster
from web import quick_score_runs
from web.server import create_app
from web.state import AppState

BASE = "http://127.0.0.1:8600"
TRAIN_CSV = ROOT / "mcp" / "data" / "training" / "sg_quick_score_train.csv"
TEST_CSV = ROOT / "mcp" / "data" / "training" / "sg_quick_score_test.csv"


def small_csv(path, per_label: int) -> bytes:
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    chosen = [r for r in rows if r["label"] == "scam"][:per_label] + [r for r in rows if r["label"] == "genuine"][:per_label]
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=["text", "label"], extrasaction="ignore")
    writer.writeheader()
    writer.writerows(chosen)
    return out.getvalue().encode()


# ---- settings ---------------------------------------------------------------------------

def test_bert_and_tfidf_settings_check_their_limits():
    assert BertParams().base_model == "google-bert/bert-base-uncased" and TfidfParams().steps == 450
    assert BertParams(batch_size=8.0).batch_size == 8 and isinstance(BertParams(batch_size=8.0).batch_size, int)
    for bad in (dict(lr=1.0), dict(max_length=4096), dict(class_weights="heavy"), dict(base_model="a b"),
                dict(scheduler="warp"), dict(gpu="a40;rm")):
        with pytest.raises(ClusterError):
            BertParams(**bad)
    with pytest.raises(ClusterError):
        TfidfParams(steps=0)
    with pytest.raises(ClusterError, match="Unknown settings"):
        BertParams.from_dict({"lora_r": 8})


# ---- cluster job ------------------------------------------------------------------------

class QsCluster(FakeCluster):
    """FakeCluster with a model cache and a finished setup."""

    def __init__(self, cached=("google-bert/bert-base-uncased",), setup="ready", **kwargs):
        super().__init__(**kwargs)
        self.cached, self.setup = set(cached), setup

    def _model_sizes(self):
        return {m: 1 for m in self.cached}

    def setup_state(self):
        return self.setup

    def list_dir(self, remote_path):
        return []


def test_quick_score_job_uploads_and_submits_under_its_own_name():
    c = QsCluster()
    assert c.start_quick_score("qs1", b'{"text": "a", "label": "scam"}\n', BertParams(hours=3), b"{}\n") == "555"
    ws = "/home/me/scratch/scamlens"
    assert f"{ws}/qs_runs/qs1/dataset.jsonl" in c.uploads and f"{ws}/qs_runs/qs1/test.jsonl" in c.uploads
    assert json.loads(c.uploads[f"{ws}/qs_runs/qs1/params.json"])["base_model"] == "google-bert/bert-base-uncased"
    assert f"{ws}/scripts/quick_score_train.py" in c.uploads and f"{ws}/scripts/quick_score.sbatch" in c.uploads
    submit = next(cmd for cmd in c.commands if "sbatch" in cmd)
    assert "--job-name=scamlens-qscore-qs1" in submit and "--time=03:00:00" in submit and "quick_score.sbatch" in submit
    assert not any("snapshot_download" in cmd for cmd in c.commands)  # already cached


def test_missing_base_model_is_downloaded_on_the_login_node_first():
    c = QsCluster(cached=())
    c.start_quick_score("qs1", b"{}\n", BertParams())
    download = next(cmd for cmd in c.commands if "snapshot_download" in cmd)
    assert "google-bert/bert-base-uncased" in download and "safetensors" in download
    assert c.commands.index(download) < next(i for i, cmd in enumerate(c.commands) if "sbatch" in cmd)


def test_base_model_download_needs_the_setup():
    with pytest.raises(ClusterError, match="setup"):
        QsCluster(cached=(), setup="not_started").start_quick_score("qs1", b"{}\n", BertParams())


@pytest.mark.parametrize("name", ["../evil", "a b", "$(id)", ""])
def test_unsafe_quick_score_names_never_reach_the_shell(name):
    c = QsCluster()
    with pytest.raises(ClusterError):
        c.start_quick_score(name, b"{}\n", BertParams())
    assert not c.commands and not c.uploads


def test_quick_score_runs_stay_apart_from_llm_runs():
    jobs = ("1|scamlens-qscore-qs1|RUNNING|1:00|2:00:00|avenue|avenue\n"
            "2|scamlens-finetune-v1|RUNNING|1:00|8:00:00|lucas|lucas\n")
    c = QsCluster(jobs=jobs)
    assert [r["name"] for r in c.qs_runs()] == ["qs1"]
    assert [r["name"] for r in c.runs()] == ["v1"]


class LocalShellCluster(FakeCluster):
    """Runs the listing command with this machine's bash, against a folder laid out like the cluster workspace."""

    def run(self, command, timeout=60):
        if command.startswith("squeue"):
            return super().run(command, timeout)
        import subprocess
        self.commands.append(command)
        done = subprocess.run(["bash", "-c", command], capture_output=True, text=True, timeout=timeout)
        return done.returncode, "login banner\n" + done.stdout, done.stderr


def test_listing_quick_score_runs_is_one_command_and_skips_files_the_laptop_has(tmp_path):
    ws = tmp_path / "ws"
    for folder, files in {"qs_runs/done": {"params.json": '{"lr": 3e-05}'}, "qs_runs/stopped": {"params.json": '{"lr": 1}'},
                          "qs_runs/known": {"params.json": '{"lr": 2}'}, "qs_runs/has space": {},
                          "qs_models/done": {"metrics.json": '{"val_f1_after": 0.98}'},
                          "qs_models/known": {"metrics.json": "{}"}, "qs_models/half": {}}.items():
        (ws / folder).mkdir(parents=True)
        for name, text in files.items():
            (ws / folder / name).write_text(text)
    c = LocalShellCluster(jobs="1|scamlens-qscore-queued|PENDING|0:00|2:00:00|(None)|(Priority)\n")
    c.workspace = str(ws)
    runs = {r["name"]: r for r in c.qs_runs(with_files=True, known={"known"})}
    assert set(runs) == {"done", "stopped", "known", "queued"}          # "has space" fails the name check
    assert runs["done"]["state"] == "FINISHED" and runs["done"]["params"] == {"lr": 3e-05}
    assert runs["done"]["metrics"] == {"val_f1_after": 0.98}
    assert runs["stopped"]["state"] == "STOPPED" and runs["stopped"]["params"] == {"lr": 1}
    assert runs["known"]["state"] == "FINISHED" and runs["known"]["params"] is runs["known"]["metrics"] is None
    assert runs["queued"]["state"] == "PENDING" and "half" not in runs  # a model folder without metrics.json
    assert len(c.commands) == 2                                         # squeue and one listing, however many runs
    plain = {r["name"]: r for r in c.qs_runs()}
    assert plain["done"]["state"] == "FINISHED" and plain["done"]["params"] is None   # no files unless asked


def test_base_model_cant_be_deleted_while_a_quick_score_job_trains_on_it():
    c = QsCluster(jobs="1|scamlens-qscore-qs1|RUNNING|1:00|2:00:00|avenue|avenue\n")
    c.read_text = lambda path: json.dumps({"base_model": "google-bert/bert-base-uncased"}) if path.endswith("params.json") else None
    with pytest.raises(ClusterError, match="quick_score run 'qs1'"):
        c.delete_model("google-bert/bert-base-uncased")


# ---- the cluster training script (no torch needed) -------------------------------------

def test_training_script_helpers(tmp_path):
    path = tmp_path / "d.jsonl"
    path.write_text('{"text": "pay now", "label": "scam"}\n{"text": "hi", "label": "genuine"}\n'
                    '{"text": "", "label": "scam"}\n{"text": "x", "label": "maybe"}\n')
    rows = load_rows(path)
    assert rows == [{"text": "pay now", "label": "scam"}, {"text": "hi", "label": "genuine"}]
    assert class_weights(["scam", "genuine", "genuine", "genuine"], "balanced") == [4 / 6, 2.0]
    assert class_weights(["scam", "genuine"], "none") is None and class_weights(["scam"], "balanced") is None
    assert f1_for_scam([1, 0, 1, 1], [1, 0, 0, 1]) == pytest.approx(0.8)
    val = qs_metrics_row({"eval_loss": 0.3, "eval_f1": 0.9, "epoch": 1}, 10, 20, 0.0)
    assert val["val_loss"] == 0.3 and val["val_f1"] == 0.9
    assert "val_f1" not in qs_metrics_row({"loss": 0.5, "learning_rate": 1e-5, "epoch": 1}, 5, 20, 0.0)
    result = eval_result(rows, [0.9, 0.1], "test")
    assert result["status"] == "ok" and result["rows"][0] == {"text": "pay now", "label": "scam", "prob": 0.9}


# ---- training data: template groups, the grouped split, and the data build ---------------

AGENCY_SWAP = [f"This is {a}. Your NRIC was used to register a phone number for scams. Press 1 to speak to an officer."
               for a in ("MOH", "HDB", "SPF", "ICA", "CPF")]


def test_one_template_with_names_and_numbers_swapped_is_one_group():
    texts = AGENCY_SWAP + [
        "DBS: A refund of SGD 201.93 is ready. Claim it at https://dbs-refund-sg.top within 2 hours.",
        "OCBC: A refund of SGD 7.99 is ready. Claim it at ocbc.sg-claim.xyz within 12 hours.",
        "Hey, are we still meeting at Clementi MRT at 7?",
        "Your Singtel bill of $45.20 is due on 12 Mar. Pay in the My Singtel app.",
    ]
    groups = template_groups(texts)
    assert len(set(groups[:5])) == 1 and groups[5] == groups[6]
    assert len({groups[0], groups[5], groups[7], groups[8]}) == 4
    assert template_groups(["", "🙂"]) == [0, 1]   # no words: each its own group


def test_group_split_keeps_each_template_on_one_side():
    rows = ([{"text": t, "label": "scam"} for t in AGENCY_SWAP]
            + [{"text": f"Lucky draw winner {i}! Claim your prize at prize{i}.top now.", "label": "scam"} for i in range(5)]
            + [{"text": t, "label": "genuine"} for t in (
                "See you at the void deck later", "Mum says dinner at 7", "Can you buy milk on the way home",
                "Meeting moved to 3pm", "Your Singtel bill is due on 12 Mar", "Happy birthday! Cake at my place",
                "Train delayed, reaching in 10 min", "Did you feed the cat this morning")])
    groups = template_groups([r["text"] for r in rows])
    group_of = dict(zip((r["text"] for r in rows), groups))
    train, val, n_groups = group_split(rows, 0.3, 42)
    assert sorted(r["text"] for r in train + val) == sorted(r["text"] for r in rows) and n_groups == len(set(groups))
    assert not {group_of[r["text"]] for r in train} & {group_of[r["text"]] for r in val}
    assert {r["label"] for r in val} == {"scam", "genuine"}
    assert sum(r["label"] == "genuine" for r in val) == int(8 * 0.3)   # singletons fill the share exactly
    assert sum(r["label"] == "scam" for r in val) == 5                 # 10 scams in two groups of 5: one group
    assert group_split(rows[:5], 0.3, 42)[1] == [] and group_split(rows, 0, 42)[1] == []


def test_prepare_caps_nus_and_templates_skips_unreviewed_drafts_and_protects_check_sets(tmp_path, monkeypatch, capsys):
    fields = ["id", "text", "label", "scam_type", "origin", "subset"]

    def write(path, rows):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    probe = "Maybank: Your card ending 1234 was used at NTUC FairPrice on 08 Nov. If not you, call 1800 629 2265."
    reviewed = "Shopee: Your order has shipped. Track it in the Shopee app."
    nus = ["u reach home already?", "ok see you at the mrt later", "mum asks if you want dinner", "bring umbrella leh"]
    write(tmp_path / "seed.csv", [{"id": "s1", "text": "Hey, lunch at 12 tmr?", "label": "genuine", "origin": "verbatim"}]
          + [{"id": f"n{i}", "text": t, "label": "genuine", "origin": "nus_sms_corpus"} for i, t in enumerate(nus)])
    write(tmp_path / "bench.csv",
          [{"id": f"b{i}", "text": t, "label": "scam", "scam_type": "government_impersonation", "subset": "synthetic",
            "origin": "synthetic_template"} for i, t in enumerate(AGENCY_SWAP)]
          + [{"id": "b9", "text": probe.replace("08 Nov", "09 Nov"), "label": "genuine", "scam_type": "bank_alert",
              "subset": "synthetic", "origin": "synthetic_template"},
             {"id": "core1", "text": "Your parcel is held. Pay $2 at parcel-fee.top", "label": "scam",
              "scam_type": "parcel_phishing", "subset": "core", "origin": "written"}])
    write(tmp_path / "drafted.csv", [
        {"id": "d1", "text": reviewed, "label": "genuine", "scam_type": "delivery", "origin": "llm_reviewed"},
        {"id": "d2", "text": "eh bro my cousin got side job $200 a day just like videos, want intro?", "label": "scam",
         "scam_type": "job_scam", "origin": "llm_draft"}])
    (tmp_path / "agent.jsonl").write_text("")
    (tmp_path / "probe.jsonl").write_text(json.dumps({"text": probe, "label": "genuine"}) + "\n")
    for name, file in [("SEED_AND_NUS", "seed.csv"), ("BENCHMARK", "bench.csv"), ("DRAFTED", "drafted.csv"),
                       ("AGENT_TEST", "agent.jsonl"), ("PROBE", "probe.jsonl"), ("HOLDOUT", "missing.jsonl"),
                       ("OUT_TRAIN", "train.csv"), ("OUT_TEST", "test.csv")]:
        monkeypatch.setattr(prep, name, tmp_path / file)
    monkeypatch.setattr(prep, "ROOT", tmp_path)
    monkeypatch.setattr("sys.argv", ["prep", "--per-label", "2", "--max-per-template", "2", "--max-nus", "2"])
    prep.main()

    texts = [r["text"] for r in csv.DictReader(open(tmp_path / "train.csv", encoding="utf-8"))]
    assert sum(t in AGENCY_SWAP for t in texts) == 2       # five copies of one template, capped at 2
    assert sum(t in nus for t in texts) == 2 and "Hey, lunch at 12 tmr?" in texts   # NUS chat sampled, seed kept
    assert reviewed in texts                               # reviewed draft kept
    assert not any("side job" in t for t in texts)         # draft not yet reviewed is left out
    assert not any("09 Nov" in t for t in texts)           # near-copy of a probe row dropped
    assert [r["id"] for r in csv.DictReader(open(tmp_path / "test.csv", encoding="utf-8"))] == ["core1"]
    assert "Training data report" in capsys.readouterr().out


def test_report_lists_the_targets_the_data_misses():
    train = ([{"text": f"DBS: Verify at dbs-{i}.top now", "label": "scam", "scam_type": "bank_phishing"} for i in range(20)]
             + [{"text": f"see you at {i}", "label": "genuine", "scam_type": "personal"} for i in range(20)])
    test = [{"text": "x", "label": "scam", "scam_type": "loan_scam"}]
    missed = prep.report(train, test, {})
    assert len(missed) == 3 and "Brand:" in missed[0] and "link" in missed[1] and "loan_scam 0" in missed[2]
    balanced = train + [{"text": f"OCBC: Your statement is ready at ocbc.com ({i})", "label": "genuine",
                         "scam_type": "bank_alert"} for i in range(20)]
    balanced += [{"text": f"Loan approved {i}, pay fee", "label": "scam", "scam_type": "loan_scam"} for i in range(15)]
    assert not any("Brand" in m or "link" in m or "loan" in m for m in prep.report(balanced, test, {}))


# ---- uploaded files ---------------------------------------------------------------------

def test_classifier_files_in_every_format():
    csv_rows = prepare_classifier_dataset("a.csv", b"text,label\nPay now,scam\nHi mum,genuine\nPay now,scam\n")
    assert csv_rows.counts == {"scam": 1, "genuine": 1} and csv_rows.skipped == ["row 3: duplicate"]
    uci = prepare_classifier_dataset("uci_sms_spam", b"ham\tGo until jurong point\nspam\tWIN a prize now\n")
    assert uci.rows == [{"text": "Go until jurong point", "label": "genuine"}, {"text": "WIN a prize now", "label": "scam"}]
    jsonl = prepare_classifier_dataset("a.jsonl", b'{"message": "x", "is_scam": 1}\nnot json\n')
    assert jsonl.rows == [{"text": "x", "label": "scam"}] and "row 2" in jsonl.skipped[0]
    assert any("same label" in w for w in jsonl.warnings)
    with pytest.raises(ValueError):
        prepare_classifier_dataset("a.csv", b"foo,bar\n1,2\n")
    assert classifier_overlap([{"text": "PAY  now"}], csv_rows.rows) == 1


# ---- web flow ---------------------------------------------------------------------------

@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(quick_score_runs, "STORE_DIR", tmp_path / "quick_score")
    monkeypatch.delenv("SCAMLENS_QUICK_SCORE_MODEL", raising=False)
    monkeypatch.setattr("web.state.list_models", lambda *a, **k: (_ for _ in ()).throw(ConnectionError()))
    state = AppState()
    state.metrics_poll_s = 0.01
    with TestClient(create_app(state), base_url=BASE) as c:
        c.app_state = state
        yield c


def check(client, filename, data, role="train", against=None):
    url = f"/api/quick-score/check?filename={filename}&role={role}" + (f"&against={against}" if against else "")
    response = client.post(url, content=data)
    assert response.status_code == 200, response.text
    return response.json()


def wait_for(client, kind):
    for _ in range(600):
        jobs = client.get(f"/api/jobs?kind={kind}").json()
        if jobs and all(j["status"] != "running" for j in jobs):
            return jobs
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_check_reports_counts_and_test_overlap(client):
    train = check(client, "sg_train.csv", small_csv(TRAIN_CSV, 30))
    assert train["counts"] == {"scam": 30, "genuine": 30} and train["rows"] == 60
    test = check(client, "t.csv", small_csv(TRAIN_CSV, 5), role="test", against=train["id"])
    assert test["warnings"][0].startswith("10 of 10 test rows are also in the training data")
    llm = client.post("/api/finetune/check?filename=a.csv", content=b"text,label\nPay,scam\nHi,genuine\n").json()
    response = client.post("/api/quick-score/submit", json={"kind": "tfidf", "name": "x", "dataset_ids": [llm["id"]]})
    assert response.status_code == 400 and "LLM" in response.json()["detail"]


def test_tfidf_run_scores_against_live_and_goes_live_with_undo(client, tmp_path):
    train = check(client, "sg_train.csv", small_csv(TRAIN_CSV, 60))
    test = check(client, "test.csv", small_csv(TEST_CSV, 20), role="test", against=train["id"])
    response = client.post("/api/quick-score/submit", json={
        "kind": "tfidf", "name": "tf1", "dataset_ids": [train["id"]], "test_dataset_id": test["id"],
        "params": {"steps": 100, "max_word_features": 500, "max_char_features": 500}})
    assert response.status_code == 200, response.text
    jobs = wait_for(client, "qs-train")
    assert jobs[0]["status"] == "done", jobs

    runs = client.get("/api/quick-score/runs").json()
    run = next(r for r in runs["runs"] if r["name"] == "tf1")
    assert run["kind"] == "tfidf" and run["state"] == "FINISHED" and run["downloaded"] and not run["live"]
    assert run["params"]["steps"] == 100 and run["files"] == ["sg_train.csv"]
    assert runs["live"]["kind"] == "builtin"

    result = client.get("/api/quick-score/runs/tf1/eval").json()
    assert result["status"] == "ok" and result["rows"] == 40 and result["source"] == "test"
    assert result["candidate"]["accuracy"]["value"] is not None and result["live"]["false_positives"]["of"] == 20
    assert "Overall Validation Metrics" in client.get("/api/quick-score/runs/tf1/log").json()["log"]

    live = client.post("/api/quick-score/runs/tf1/activate").json()
    assert live["kind"] == "tfidf" and live["name"] == "tf1" and live["can_undo"]
    assert (tmp_path / "quick_score" / "linear_model.json").exists()
    assert client.get("/api/quick-score/runs").json()["runs"][0]["live"]
    # Now that this run is live, it is compared with the model it replaced instead of with itself.
    again = client.get("/api/quick-score/runs/tf1/eval").json()
    assert [m["role"] for m in again["models"]] == ["candidate", "previous"] and again["live"] is None
    assert again["models"][1]["label"] == "Previous model: built-in default"
    assert again["models"][1]["metrics"]["accuracy"] == result["live"]["accuracy"]

    assert client.post("/api/quick-score/live/undo").json()["kind"] == "builtin"
    assert not (tmp_path / "quick_score" / "linear_model.json").exists()
    assert client.post("/api/quick-score/live/undo").status_code == 400


def test_name_already_used_is_refused(client):
    train = check(client, "sg_train.csv", small_csv(TRAIN_CSV, 30))
    body = {"kind": "tfidf", "name": "tf1", "dataset_ids": [train["id"]], "params": {"steps": 20}}
    assert client.post("/api/quick-score/submit", json=body).status_code == 200
    wait_for(client, "qs-train")
    assert "already exists" in client.post("/api/quick-score/submit", json=body).json()["detail"]


def test_activating_tfidf_moves_a_live_bert_model_aside(tmp_path):
    store = quick_score_runs.ModelStore(tmp_path)
    (tmp_path / "hf_model").mkdir()
    (tmp_path / "hf_model" / "config.json").write_text("{}")
    (tmp_path / "linear_model.json").write_text('{"old": true}')
    assert store.live()["kind"] == "bert"
    store.set_meta("tf1", kind="tfidf", status="ready")
    (store.candidate("tf1") / "linear_model.json").write_text('{"new": true}')

    live = store.activate("tf1")
    assert live["kind"] == "tfidf" and live["name"] == "tf1"
    assert not (tmp_path / "hf_model").exists() and json.loads((tmp_path / "linear_model.json").read_text()) == {"new": True}

    assert store.undo()["kind"] == "bert"
    assert (tmp_path / "hf_model" / "config.json").exists()
    assert json.loads((tmp_path / "linear_model.json").read_text()) == {"old": True}


def test_activating_bert_copies_only_the_model_files(tmp_path):
    store = quick_score_runs.ModelStore(tmp_path)
    store.set_meta("b1", kind="bert", status="ready")
    folder = store.candidate("b1")
    for f in ("config.json", "model.safetensors", "tokenizer.json", "eval.json", "params.json"):
        (folder / f).write_text("{}")
    assert store.activate("b1")["kind"] == "bert"
    assert sorted(p.name for p in (tmp_path / "hf_model").iterdir()) == ["config.json", "model.safetensors", "tokenizer.json"]
    with pytest.raises(ValueError, match="Download it first"):
        store.set_meta("b2", kind="bert", status="cluster") and store.activate("b2")


def test_env_override_is_reported(tmp_path, monkeypatch):
    monkeypatch.setenv("SCAMLENS_QUICK_SCORE_MODEL", "builtin")
    assert quick_score_runs.ModelStore(tmp_path).live()["override"] == "builtin"


class ConnectedQsCluster(QsCluster):
    alive = True
    user, host = "me", "origami"

    def close(self):
        pass


class ListingCluster(ConnectedQsCluster):
    """Answers qs_runs() directly and records which runs the laptop said it already has."""

    def __init__(self):
        super().__init__()
        self.known_seen = []

    def qs_runs(self, with_files=False, known=()):
        self.known_seen.append(set(known))
        files = lambda name, p, m: {"params": None if name in known else p, "metrics": None if name in known else m}
        return [{"name": "b9", "state": "FINISHED", "job": None, **files("b9", {"lr": 3e-05}, {"val_f1_after": 0.98})},
                {"name": "b10", "state": "STOPPED", "job": None, **files("b10", {"lr": 1e-06}, None)}]


def test_finished_cluster_runs_are_fetched_once_then_read_from_the_laptop(client, tmp_path):
    client.app_state.cluster = cluster = ListingCluster()
    first = {r["name"]: r for r in client.get("/api/quick-score/runs").json()["runs"]}
    assert cluster.known_seen == [set()]
    folder = tmp_path / "quick_score" / "candidates"
    assert json.loads((folder / "b9" / "params.json").read_text()) == {"lr": 3e-05}
    assert not (folder / "b10").exists()            # not finished: its settings could still change on resume
    second = {r["name"]: r for r in client.get("/api/quick-score/runs").json()["runs"]}
    assert "b9" in cluster.known_seen[1] and "b10" not in cluster.known_seen[1]
    for runs in (first, second):                    # the same answer, whether fetched or read from the laptop
        assert runs["b9"]["params"] == {"lr": 3e-05} and runs["b9"]["metrics"] == {"val_f1_after": 0.98}
        assert runs["b10"]["params"] == {"lr": 1e-06} and runs["b10"]["state"] == "STOPPED"


def test_bert_submit_goes_to_the_cluster(client):
    cluster = ConnectedQsCluster()
    client.app_state.cluster = cluster
    train = check(client, "sg_train.csv", small_csv(TRAIN_CSV, 30))
    response = client.post("/api/quick-score/submit", json={
        "kind": "bert", "name": "b1", "dataset_ids": [train["id"]], "params": {"epochs": 1}})
    assert response.status_code == 200, response.text
    assert response.json()["job_id"] == "555"
    uploaded = cluster.uploads["/home/me/scratch/scamlens/qs_runs/b1/dataset.jsonl"].decode().splitlines()
    assert len(uploaded) == 60 and json.loads(uploaded[0])["label"] in ("scam", "genuine")
    bad = client.post("/api/quick-score/submit", json={
        "kind": "bert", "name": "b2", "dataset_ids": [train["id"]], "params": {"lr": 5}})
    assert bad.status_code == 400


def test_tfidf_settings_reach_the_optimiser(tmp_path, monkeypatch):
    from scripts import train_quick_score as tqs
    seen = []
    real = tqs._fit_sparse_logreg

    def spy(*args, **kwargs):
        seen.append({k: kwargs[k] for k in ("l2_c", "lr", "steps")})
        return real(*args, **kwargs)

    monkeypatch.setattr(tqs, "_fit_sparse_logreg", spy)
    texts = ["Pay the fee now at bit.ly/x", "See you at lunch"] * 10
    labels = tqs.np.asarray([1, 0] * 10)
    tqs.train_linear(texts, labels, tmp_path / "m.json", l2_c=7.0, lr=0.1, steps=30, prior_blend=0.5)
    assert seen and all(s == {"l2_c": 7.0, "lr": 0.1, "steps": 30} for s in seen)
    assert json.loads((tmp_path / "m.json").read_text())["structural_prior_blend"] == 0.5


def test_stopped_or_failed_tfidf_names_can_be_trained_again(client):
    train = check(client, "sg_train.csv", small_csv(TRAIN_CSV, 30))
    body = {"kind": "tfidf", "name": "tf1", "dataset_ids": [train["id"]], "params": {"steps": 20}}
    store = quick_score_runs.store()
    # Left behind by an app restart in the middle of training: meta says training, no job, a stray file.
    store.set_meta("tf1", kind="tfidf", status="training")
    (store.candidate("tf1") / "log.txt").write_text("half a run")
    assert client.get("/api/quick-score/runs").json()["runs"][0]["state"] == "STOPPED"
    assert client.post("/api/quick-score/submit", json=body).status_code == 200
    wait_for(client, "qs-train")
    run = client.get("/api/quick-score/runs").json()["runs"][0]
    assert run["state"] == "FINISHED" and "half a run" not in client.get("/api/quick-score/runs/tf1/log").json()["log"]
    # Finished with a model: the name is taken now.
    assert "already exists" in client.post("/api/quick-score/submit", json=body).json()["detail"]
    store.set_meta("tf1", status="failed")
    assert client.post("/api/quick-score/submit", json=body).status_code == 200
    wait_for(client, "qs-train")
    bert = client.post("/api/quick-score/submit", json={**body, "kind": "bert"})
    assert bert.status_code == 400 and "tfidf run" in bert.json()["detail"]


def test_a_stopped_bert_run_can_be_resubmitted_to_resume(client):
    cluster = ConnectedQsCluster()
    client.app_state.cluster = cluster
    train = check(client, "sg_train.csv", small_csv(TRAIN_CSV, 30))
    body = {"kind": "bert", "name": "b1", "dataset_ids": [train["id"]], "params": {"epochs": 1, "hours": 1}}
    assert client.post("/api/quick-score/submit", json=body).status_code == 200
    first = quick_score_runs.store().meta("b1")["created"]
    assert abs(first - time.time()) < 60   # the submit time, which the runs list sorts by
    # The job stopped without a model. Same name, files and settings, more hours: submitted again.
    params = cluster.uploads["/home/me/scratch/scamlens/qs_runs/b1/params.json"]
    cluster.read_text = lambda path: params.decode() if path.endswith("b1/params.json") else None
    time.sleep(0.01)
    again = client.post("/api/quick-score/submit", json={**body, "params": {"epochs": 1, "hours": 4}})
    assert again.status_code == 200, again.text
    assert sum("sbatch" in cmd for cmd in cluster.commands) == 2
    assert quick_score_runs.store().meta("b1")["created"] == first   # a resumed run keeps its first submit time
    # Different settings would mix two runs' checkpoints, so the cluster refuses.
    changed = client.post("/api/quick-score/submit", json={**body, "params": {"epochs": 2}})
    assert changed.status_code == 400 and "different settings" in changed.json()["detail"]
    # Once downloaded, the name is taken.
    (quick_score_runs.store().candidate("b1") / "config.json").write_text("{}")
    assert "already exists" in client.post("/api/quick-score/submit", json=body).json()["detail"]


def test_every_run_is_also_compared_with_the_fixed_baseline(client, tmp_path):
    store = quick_score_runs.store()
    train = check(client, "sg_train.csv", small_csv(TRAIN_CSV, 60))
    test = check(client, "test.csv", small_csv(TEST_CSV, 20), role="test", against=train["id"])
    for name, steps in (("old", 20), ("new", 100)):
        body = {"kind": "tfidf", "name": name, "dataset_ids": [train["id"]], "test_dataset_id": test["id"],
                "params": {"steps": steps, "max_word_features": 500, "max_char_features": 500}}
        assert client.post("/api/quick-score/submit", json=body).status_code == 200
        wait_for(client, "qs-train")
    # "old" plays the original repo model: it becomes the baseline and the live model.
    store.baseline.parent.mkdir(parents=True)
    store.baseline.write_bytes((store.candidate("old") / "linear_model.json").read_bytes())
    store.activate("old")

    result = client.get("/api/quick-score/runs/new/eval").json()
    # The live model is the baseline, so it is shown once and labelled as the baseline.
    assert [(m["role"], m["label"]) for m in result["models"]] == [
        ("candidate", "new (this run)"), ("live", "Live model: original repo model (baseline)")]

    client.post("/api/quick-score/runs/new/activate")
    result = client.get("/api/quick-score/runs/new/eval").json()
    assert [(m["role"], m["label"]) for m in result["models"]] == [
        ("candidate", "new (this run)"), ("previous", "Previous model: original repo model (baseline)")]

    # A third model goes live: "new" is compared with the live one and with the baseline, as separate rows.
    store.undo()
    store.set_meta("other", kind="tfidf", status="ready")
    (store.candidate("other") / "linear_model.json").write_bytes((store.candidate("new") / "linear_model.json").read_bytes())
    store.activate("other")
    result = client.get("/api/quick-score/runs/new/eval").json()
    assert [m["role"] for m in result["models"]] == ["candidate", "live", "baseline"]
    assert result["models"][2]["label"] == "Original repo model (baseline)"


def test_runs_are_listed_newest_first(client, tmp_path):
    candidates = tmp_path / "quick_score" / "candidates"
    for name, created in (("google-bert-v2", 200.0), ("google-bert-v10", 300.0), ("google-bert-v9", 250.0)):
        (candidates / name).mkdir(parents=True)
        (candidates / name / "meta.json").write_text(json.dumps({"kind": "bert", "status": "ready", "created": created}))
    (candidates / "older").mkdir()   # from before meta.json recorded a time: the folder's own time is used
    (candidates / "older" / "meta.json").write_text(json.dumps({"kind": "bert", "status": "ready"}))
    runs = client.get("/api/quick-score/runs").json()["runs"]
    # "older" was made just now, so it is newest; then by created, not by name (v10 after v9 alphabetically)
    assert [r["name"] for r in runs] == ["older", "google-bert-v10", "google-bert-v9", "google-bert-v2"]
    assert runs[1]["created"] == 300.0 and runs[0]["created"] > 300.0


def test_deleting_a_tfidf_run_removes_it_but_never_the_live_one(client, tmp_path):
    train = check(client, "sg_train.csv", small_csv(TRAIN_CSV, 30))
    for name in ("tf1", "tf2"):
        body = {"kind": "tfidf", "name": name, "dataset_ids": [train["id"]], "params": {"steps": 20}}
        assert client.post("/api/quick-score/submit", json=body).status_code == 200
        wait_for(client, "qs-train")
    client.post("/api/quick-score/runs/tf1/activate")

    refused = client.delete("/api/quick-score/runs/tf1")
    assert refused.status_code == 409 and "live" in refused.json()["detail"]
    response = client.delete("/api/quick-score/runs/tf2")
    assert response.status_code == 200 and response.json()["removed"] == ["laptop"]
    assert [r["name"] for r in client.get("/api/quick-score/runs").json()["runs"]] == ["tf1"]
    assert not (tmp_path / "quick_score" / "candidates" / "tf2").exists()
    assert client.delete("/api/quick-score/runs/Bad;name").status_code == 400


def test_deleting_a_bert_run_removes_both_cluster_folders(client, tmp_path):
    folder = tmp_path / "quick_score" / "candidates" / "b1"
    folder.mkdir(parents=True)
    (folder / "meta.json").write_text('{"kind": "bert", "status": "ready"}')

    assert "Connect" in client.delete("/api/quick-score/runs/b1").json()["detail"]   # not connected: refused
    assert folder.exists()

    cluster = ConnectedQsCluster()
    client.app_state.cluster = cluster
    response = client.delete("/api/quick-score/runs/b1")
    assert response.status_code == 200 and response.json()["removed"] == ["cluster", "laptop"]
    rm = [c for c in cluster.commands if c.startswith("rm -rf")]
    assert rm == ["rm -rf -- /home/me/scratch/scamlens/qs_runs/b1 /home/me/scratch/scamlens/qs_models/b1"]
    assert not folder.exists()


def test_a_bert_run_still_training_is_not_deleted(client):
    cluster = ConnectedQsCluster(jobs="9|scamlens-qscore-b1|RUNNING|1:00|2:00:00|avenue|avenue\n")
    client.app_state.cluster = cluster
    response = client.delete("/api/quick-score/runs/b1")
    assert response.status_code == 409 and "Cancel it first" in response.json()["detail"]
    assert not any(c.startswith("rm -rf") for c in cluster.commands)
