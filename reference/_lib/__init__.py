"""Shared plan-local helpers for reference plans (NOT the core library).

Import from a plan with:
    import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _lib import <module>
Helpers read only info / obs / ctx.kin (no simulator state), like the plans.
"""
