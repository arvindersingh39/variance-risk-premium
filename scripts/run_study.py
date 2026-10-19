"""Run the M4 stage after an existing M3 handoff has been produced."""

def main(argv: list[str] | None = None) -> int:
    """Return zero after M4 writes its outputs; expose argparse command-line entry.

    Required arguments: --stage m4, --m3-handoff PATH, --seed INT, --output-dir
    PATH. Optional --n-draws (default 500). The trusted local pickle handoff is
    a mapping with keys logret,tbill3m,vix (Series), first_stage (dict of M3
    FirstStageFit objects), winners (list[int] read upstream from M3 selection),
    frequency ('daily' or 'monthly') and tbill_units ('annualized_percent' or
    'monthly_percent'). Require every key to avoid silent unit assumptions.
    Never unpickle untrusted inputs. Configure INFO logging, load the completed
    M3 artifact once, and invoke bhvrp.m4.run_m4 with these explicit arguments.
    Do not rerun M3, overwrite existing selection code or invent an undocumented
    M3 callable. The stage is composable after M3 either by this handoff CLI
    or by calling run_m4 directly in an existing Python study workflow.
    """
    raise NotImplementedError
