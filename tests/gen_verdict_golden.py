"""Print the serialised verdicts for `regression_corpus` as JSON (used to build the golden file
from a 0.6.9 checkout: `PYTHONPATH=<0.6.9>/src:tests python tests/gen_verdict_golden.py`)."""

from __future__ import annotations

import json
import sys

from regression_corpus import build_cases

from epistemic_guard import ReceiptSupervisor

CONFIGS = {
    "default": {},
    "all_flags": {
        "flag_unfulfilled_promises": True,
        "flag_undisclosed_mutations": True,
        "verify_output_values": True,
        "flag_tainted_call_args": True,
    },
}


def generate() -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    for cfg_name, kwargs in CONFIGS.items():
        sup = ReceiptSupervisor(device="CPU", warn_on_missing=False, **kwargs)  # type: ignore[arg-type]
        res: dict[str, object] = {}
        for name, narration, receipts, prompt in build_cases():
            v = sup.verify_narration(narration, receipts=receipts, user_prompt=prompt)
            d = v.model_dump(mode="json")
            d.pop("latency_ms", None)
            res[name] = d
        out[cfg_name] = res
    return out


if __name__ == "__main__":
    json.dump(generate(), sys.stdout, indent=1, sort_keys=True)
