from pathlib import Path

import pytest

from mtfsolarnet.config import ExperimentConfig, load_config, n_outputs

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_load_smoke_config():
    cfg = load_config(REPO_ROOT / "configs" / "smoke.yaml")
    assert cfg.name == "smoke" and cfg.epochs == 1 and cfg.max_train_samples == 2000
    assert cfg.seeds == (0,)
    assert (cfg.input, cfg.gate, cfg.temporal, cfg.fusion) == (
        "bands", "ordinal", "transformer", "gated"
    )


def test_defaults_and_types(tmp_path):
    p = tmp_path / "x.yaml"
    p.write_text("name: x\ninput: none\ntemporal: gru\nseeds: [3, 4]\ninit_from: {a5: r1}\n")
    cfg = load_config(p)
    assert cfg.seeds == (3, 4) and isinstance(cfg.seeds, tuple)
    assert cfg.init_from == {"a5": "r1"}
    assert ExperimentConfig(name="a").init_from == {}
    assert ExperimentConfig(name="a").seeds == (0, 1, 2)


def test_unknown_key_is_rejected(tmp_path):
    p = tmp_path / "x.yaml"
    p.write_text("name: x\nlearning_rate: 0.1\n")
    with pytest.raises(ValueError, match="learning_rate"):
        load_config(p)


@pytest.mark.parametrize("line", ["lr: 1e-3", "weight_decay: '0.01'", "epochs: true"])
def test_non_numeric_value_in_a_numeric_field_is_rejected(tmp_path, line):
    p = tmp_path / "x.yaml"
    p.write_text(f"name: x\ninput: none\ntemporal: gru\n{line}\n")
    with pytest.raises(ValueError, match=line.split(":")[0]):
        load_config(p)


def test_missing_name_is_rejected(tmp_path):
    p = tmp_path / "x.yaml"
    p.write_text("epochs: 3\n")
    with pytest.raises(ValueError, match="name"):
        load_config(p)


@pytest.mark.parametrize("body, field", [
    ("name: x\ngate: ordinal\ninput: concat\n", "gate"),          # a gate needs band or tier tokens
    ("name: x\nlambda_kl: 0.1\ngate: none\n", "lambda_kl"),       # KL needs per-band tokens
    ("name: x\nkind: tabular\n", "tabular"),                      # tabular kind needs a tabular model
    ("name: x\nfusion: gated\ntemporal: none\n", "fusion"),       # gated fusion needs a temporal branch
    ("name: x\nfusion: late\n", "init_from"),                     # late fusion needs a5 and b7 sources
    ("name: x\nkind: tabular\ntabular: xgboost\ninput: bands\ngate: ordinal\n", "input"),   # R3a
    ("name: x\ninput: none\ntemporal: none\n", "temporal"),     # R3b
    ("name: x\ninput: bands\ngate: none\ntemporal: gru\n", "gate"),    # R3c
    ("name: x\ninput: tiers\ngate: none\ntemporal: gru\n", "gate"),    # R3c
    ("name: x\ninput: none\ntemporal: gru\nwindow: 0\nmin_valid: 0\n", "window"),      # R3d
    ("name: x\ninput: none\ntemporal: gru\nmin_valid: 0\n", "min_valid"),               # R3d
    ("name: x\ninput: none\ntemporal: gru\nwindow: 4\nmin_valid: 5\n", "min_valid"),   # R3d
    ("name: x\ninput: sideways\ntemporal: gru\n", "input"),                      # invalid enum value
    ("name: x\ngate: sometimes\ntemporal: gru\ninput: none\n", "gate"),                       # invalid Literal value
    ("name: x\nkind: tabular\ntabular: svm\ninput: none\n", "tabular"),    # invalid Optional[Literal] value
    ("name: x\ntask: m5\ninput: none\ntemporal: gru\n", "task"),
])
def test_invalid_combinations(tmp_path, body, field):
    p = tmp_path / "x.yaml"
    p.write_text(body)
    with pytest.raises(ValueError, match=field):
        load_config(p)


def test_valid_combinations_load(tmp_path):
    bodies = [
        "name: t\nkind: tabular\ntabular: logreg\ninput: none\n",
        "name: t\ninput: none\ntemporal: lstm\n",
        "name: t\ninput: raw\n",
        "name: t\ninput: bands\ngate: free\nlambda_kl: 0.1\n",
        "name: t\nfusion: late\ninit_from: {a5: x, b7: y}\ninput: none\ntemporal: gru\n",
    ]
    for body in bodies:
        p = tmp_path / "x.yaml"
        p.write_text(body)
        load_config(p)


def test_kl_term_is_rejected_for_the_four_class_task(tmp_path):
    p = tmp_path / "x.yaml"
    p.write_text("name: x\ntask: class4\ninput: bands\ngate: ordinal\nlambda_kl: 0.1\n")
    with pytest.raises(ValueError, match="'lambda_kl' must be 0 when task is 'class4'.*Bernoulli"):
        load_config(p)
    p.write_text("name: x\ntask: class4\ninput: bands\ngate: ordinal\nlambda_kl: 0.0\n")
    assert load_config(p).task == "class4"


def test_n_outputs():
    assert n_outputs(ExperimentConfig(name="a")) == 1
    assert n_outputs(ExperimentConfig(name="a", task="class4")) == 4
