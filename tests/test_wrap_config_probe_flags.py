"""0.6.9: `wrap-config` forwards `--probe-settle-s` and `--probe-eventual-root`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from epistemic_guard.cli import main as cli_main
from epistemic_guard.cli import wrap_mcp_config_dict

_CFG = {"mcpServers": {"fs": {"command": "npx", "args": ["-y", "server", "."]}}}


def test_wrap_forwards_settle_and_roots(tmp_path: Path) -> None:
    out, n = wrap_mcp_config_dict(
        _CFG,
        log_dir=tmp_path,
        probe_fs="/work",
        probe_settle_s=2.5,
        probe_eventual_roots=["/mnt/a", "/mnt/b"],
    )
    assert n == 1
    args = out["mcpServers"]["fs"]["args"]
    assert args[args.index("--probe-settle-s") + 1] == "2.5"
    roots = [args[i + 1] for i, a in enumerate(args) if a == "--probe-eventual-root"]
    assert roots == ["/mnt/a", "/mnt/b"]
    assert args.index("--probe-fs") < args.index("--")
    # Default adds nothing, and unwrap restores the original entry.
    plain, _ = wrap_mcp_config_dict(_CFG, log_dir=tmp_path, probe_fs="/work")
    assert "--probe-settle-s" not in plain["mcpServers"]["fs"]["args"]
    restored, _ = wrap_mcp_config_dict(out, log_dir=tmp_path, unwrap=True)
    assert restored == _CFG


@pytest.mark.parametrize(
    "kwargs",
    [
        {"probe_eventual_roots": ["/mnt/a"]},  # no probe_fs
        {"probe_fs": "/w", "probe_eventual_roots": ["  "]},
        {"probe_fs": "/w", "probe_settle_s": -1.0},
        {"probe_fs": "/w", "probe_settle_s": float("nan")},
    ],
)
def test_wrap_validation(tmp_path: Path, kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        wrap_mcp_config_dict(_CFG, log_dir=tmp_path, **kwargs)  # type: ignore[arg-type]


def test_cli_wrap_config_flags(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = tmp_path / "mcp.json"
    cfg.write_text(json.dumps(_CFG), encoding="utf-8")
    rc = cli_main(
        [
            "wrap-config", str(cfg), "--log-dir", str(tmp_path / "logs"), "--dry-run",
            "--probe-fs", "/work", "--probe-settle-s", "1", "--probe-eventual-root", "/mnt/a",
        ]
    )
    assert rc == 0
    args = json.loads(capsys.readouterr().out)["mcpServers"]["fs"]["args"]
    assert "--probe-settle-s" in args and "/mnt/a" in args
    rc_bad = cli_main(
        ["wrap-config", str(cfg), "--dry-run", "--probe-eventual-root", "/mnt/a"]
    )
    assert rc_bad == 2
    assert "requires --probe-fs" in capsys.readouterr().err
