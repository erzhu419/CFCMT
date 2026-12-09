"""Scenario registry, seed partition guards, and server-data separation rules for Route-A CFCMT-LQ.

Enforces:
1. Canonical SUMO `.sumocfg` resolution across the 8 source scenarios (6 domains) and
   6 target scenarios across 3 held-out cities (`la`, `jinan`, `saltlake`).
2. Disjoint seed partitions (`SOURCE_SEEDS`, `ADAPT_SEEDS`, `INDEPENDENT_ADAPT_DRAWS`,
   `DEV_SEEDS`, `VIRGIN_LA_JINAN_SEEDS`, `VIRGIN_SALTLAKE_SEEDS`, and `EXPANDED_VIRGIN_SEEDS`)
   with hard programmatic leak guards.
3. Strict `--data-dir` (heavy `.npz`/`.pkl`, remote-server-only) vs `--result-dir`
   (compact JSON/Markdown summaries only) storage hygiene.
"""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import Iterable, Mapping, Sequence

DEFAULT_REMOTE_PILOT_ROOT = Path(
    "/home/erzhu419/scheduleurm_work/CFCMT_partial_cv_pilot_20261118"
)
DEFAULT_STAGED_SCENARIOS_DIR = DEFAULT_REMOTE_PILOT_ROOT / "phase0/staged_scenarios"
DEFAULT_SOURCE_SCENARIOS_DIR = DEFAULT_REMOTE_PILOT_ROOT / "source_scenarios"
DEFAULT_EXT_TARGETS_DIR = DEFAULT_REMOTE_PILOT_ROOT / "ext_targets"

DEFAULT_ROUTE_A_WORK_ROOT = Path(
    "/home/erzhu419/scheduleurm_work/CFCMT_route_a_latent_queue_20261203"
)
DEFAULT_ROUTE_A_DATA_DIR = DEFAULT_ROUTE_A_WORK_ROOT / "data"
DEFAULT_ROUTE_A_RESULT_DIR = DEFAULT_ROUTE_A_WORK_ROOT / "results"

# 8 zero-conflict source scenarios across 6 structural/geographic domains
SOURCE_SCENARIO_DOMAINS: dict[str, str] = {
    "hangzhou_4x4_repaired": "hangzhou",
    "hangzhou_4x4_hetero_repaired": "hangzhou_gudang",
    "atlanta_1x5": "atlanta",
    "cologne1": "cologne",
    "cologne3": "cologne",
    "ingolstadt7": "ingolstadt",
    "grid4x4": "resco_grid_art",
    "arterial4x4": "resco_grid_art",
}

SOURCE_DOMAINS: tuple[str, ...] = (
    "hangzhou",
    "hangzhou_gudang",
    "atlanta",
    "cologne",
    "ingolstadt",
    "resco_grid_art",
)

# 6 target scenarios across 3 external target cities
TARGET_FAMILIES: dict[str, tuple[str, ...]] = {
    "la": ("la_1x4",),
    "jinan": ("jinan_3x4_real", "jinan_3x4_real_2000", "jinan_3x4_real_2500"),
    "saltlake": ("saltlake_400s_peak", "saltlake_state_peak"),
}

ALL_TARGET_SCENARIOS: tuple[str, ...] = tuple(
    scen for fam_scens in TARGET_FAMILIES.values() for scen in fam_scens
)

SCENARIO_TO_TARGET_FAMILY: dict[str, str] = {
    scen: fam for fam, fam_scens in TARGET_FAMILIES.items() for scen in fam_scens
}

# Disjoint pre-registered seed partitions
SOURCE_SEEDS: tuple[int, ...] = (2027, 3037)
DEV_SEEDS: tuple[int, ...] = (7077, 8087)
ADAPT_SEEDS: tuple[int, ...] = (5057, 6067)
INDEPENDENT_ADAPT_DRAWS: tuple[tuple[int, int], ...] = (
    (771201, 771202),
    (771203, 771204),
    (771205, 771206),
)
VIRGIN_LA_JINAN_SEEDS: tuple[int, ...] = tuple(range(920101, 920111))
VIRGIN_SALTLAKE_SEEDS: tuple[int, ...] = tuple(range(930101, 930111))

FORBIDDEN_RESULT_SUFFIXES: frozenset[str] = frozenset(
    {".npz", ".npy", ".pkl", ".pickle", ".parquet", ".h5", ".pt", ".pth", ".ckpt"}
)
MAX_RESULT_DIR_BYTES_DEFAULT: int = 512 * 1024
MAX_RESULT_DIR_BYTES_EXPANDED: int = 2 * 1024 * 1024


def EXPANDED_VIRGIN_SEEDS(family: str = "la", count: int = 20) -> tuple[int, ...]:
    """Return deterministic expanded virgin confirmation seeds (10..30 seeds) per target city."""
    fam = str(family).strip().lower()
    n = int(count)
    if n < 10 or n > 30:
        raise ValueError(
            f"Expanded virgin confirmation count must be in [10, 30], got {count}"
        )
    if fam in {"la", "jinan"}:
        return tuple(range(920101, 920101 + n))
    if fam == "saltlake":
        return tuple(range(930101, 930101 + n))
    raise ValueError(f"Unknown target city family {family!r}; expected la, jinan, or saltlake")


get_expanded_virgin_seeds = EXPANDED_VIRGIN_SEEDS


def is_virgin_test_seed(seed: int) -> bool:
    """Return True if `seed` belongs to any held-out virgin test range (`920xxx` or `930xxx`)."""
    s = int(seed)
    return (920000 <= s <= 929999) or (930000 <= s <= 939999)


def assert_seed_partitions_disjoint() -> None:
    """Verify all pre-registered seed partitions are mutually disjoint."""
    adapt_draw_flat = tuple(s for pair in INDEPENDENT_ADAPT_DRAWS for s in pair)
    partitions: dict[str, set[int]] = {
        "source": set(SOURCE_SEEDS),
        "dev": set(DEV_SEEDS),
        "adapt": set(ADAPT_SEEDS),
        "independent_adapt_draws": set(adapt_draw_flat),
        "virgin_la_jinan_30": set(EXPANDED_VIRGIN_SEEDS("la", 30)),
        "virgin_saltlake_30": set(EXPANDED_VIRGIN_SEEDS("saltlake", 30)),
    }
    names = list(partitions)
    for idx, left in enumerate(names):
        for right in names[idx + 1 :]:
            overlap = partitions[left] & partitions[right]
            if overlap:
                raise AssertionError(
                    f"Seed partition overlap between {left} and {right}: {sorted(overlap)}"
                )
    for label in ("source", "dev", "adapt", "independent_adapt_draws"):
        leaked = [s for s in partitions[label] if is_virgin_test_seed(s)]
        if leaked:
            raise AssertionError(f"Virgin seed leaked into {label}: {leaked}")


assert_seed_partitions_disjoint()


def assert_dev_seeds_only(seeds: Iterable[int], *, context: str = "dev_diagnostic") -> tuple[int, ...]:
    """Hard guard refusing any virgin test seed (`920xxx`/`930xxx`) or non-`DEV_SEEDS` seed."""
    seed_tuple = tuple(int(s) for s in seeds)
    if not seed_tuple:
        raise ValueError(f"[{context}] Seed list must be non-empty.")
    virgin_leaks = [s for s in seed_tuple if is_virgin_test_seed(s)]
    if virgin_leaks:
        raise ValueError(
            f"[{context}] CRITICAL VIRGIN-SEED LEAK BLOCKED: seeds {virgin_leaks} "
            f"belong to held-out virgin test ranges (920xxx/930xxx); only DEV_SEEDS={DEV_SEEDS} allowed."
        )
    non_dev = [s for s in seed_tuple if s not in DEV_SEEDS]
    if non_dev:
        raise ValueError(
            f"[{context}] Only DEV_SEEDS={DEV_SEEDS} are permitted in {context}; got unauthorized seeds {non_dev}."
        )
    return seed_tuple


def target_eval_seeds_for_split(
    family: str,
    eval_split: str,
    *,
    expanded_virgin_count: int = 0,
) -> tuple[int, ...]:
    """Return exact evaluation seed tuple for `(family, eval_split)`."""
    fam = str(family).strip().lower()
    if fam not in TARGET_FAMILIES:
        raise ValueError(f"Unknown target family: {family!r}")
    split = str(eval_split).strip().lower()
    if split == "dev":
        return DEV_SEEDS
    if split == "virgin":
        if expanded_virgin_count > 0:
            return EXPANDED_VIRGIN_SEEDS(fam, expanded_virgin_count)
        return VIRGIN_SALTLAKE_SEEDS if fam == "saltlake" else VIRGIN_LA_JINAN_SEEDS
    raise ValueError(f"Unsupported eval_split={eval_split!r}; expected 'dev' or 'virgin'.")


def resolve_adaptation_seeds(adapt_draw_index: int = -1) -> tuple[int, int]:
    """Resolve primary `ADAPT_SEEDS` (`-1`) or one of the 3 `INDEPENDENT_ADAPT_DRAWS` (`0..2`)."""
    idx = int(adapt_draw_index)
    if idx == -1:
        return ADAPT_SEEDS
    if 0 <= idx < len(INDEPENDENT_ADAPT_DRAWS):
        return INDEPENDENT_ADAPT_DRAWS[idx]
    raise ValueError(
        f"adapt_draw_index must be -1 (default ADAPT_SEEDS) or in 0..{len(INDEPENDENT_ADAPT_DRAWS) - 1}, got {idx}"
    )


def _ensure_hangzhou_hetero_repaired(staged_dir: Path, source_dir: Path) -> Path:
    """Materialize `hangzhou_4x4_hetero_repaired/hangzhou_hetero.sumocfg` if needed (matching Phase 2)."""
    hz_het_dst = source_dir / "hangzhou_4x4_hetero_repaired"
    cfg_path = hz_het_dst / "hangzhou_hetero.sumocfg"
    if cfg_path.is_file():
        return cfg_path
    hz_rep_net = staged_dir / "hangzhou_4x4_repaired/hangzhou_aligned.net.xml"
    hz_het_rou = (
        source_dir / "hangzhou_4x4_hetero/hangzhou_4x4_gudang_18041610_1h_m.rou.xml"
    )
    if hz_rep_net.is_file() and hz_het_rou.is_file():
        hz_het_dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(hz_rep_net, hz_het_dst / "hangzhou_aligned.net.xml")
        shutil.copy2(hz_het_rou, hz_het_dst / "hangzhou_hetero.rou.xml")
        cfg_path.write_text(
            '<configuration><input><net-file value="hangzhou_aligned.net.xml"/>'
            '<route-files value="hangzhou_hetero.rou.xml"/></input>'
            '<time><begin value="0"/><end value="3600"/></time></configuration>\n',
            encoding="utf-8",
        )
    return cfg_path


def _resolve_saltlake_cfg(ext_targets_dir: Path, scenario: str) -> Path:
    canonical_rel = {
        "saltlake_400s_peak": (
            "saltlake_400s_200w_q1_weekday_peak/"
            "saltlake_400s_200w_q1_weekday_peak.sumocfg"
        ),
        "saltlake_state_peak": (
            "saltlake_state_university_q1_weekday_peak/"
            "saltlake_state_university_q1_weekday_peak.sumocfg"
        ),
    }[scenario]
    primary = ext_targets_dir / canonical_rel
    if primary.is_file():
        return primary
    fallback = ext_targets_dir / scenario / f"{scenario}.sumocfg"
    if fallback.is_file():
        return fallback
    return primary


def resolve_source_scenarios(
    *,
    staged_scenarios_dir: Path = DEFAULT_STAGED_SCENARIOS_DIR,
    source_scenarios_dir: Path = DEFAULT_SOURCE_SCENARIOS_DIR,
    must_exist: bool = True,
) -> dict[str, Path]:
    """Resolve the 8 source `.sumocfg` paths across the 6 source domains."""
    staged_dir = Path(staged_scenarios_dir)
    source_dir = Path(source_scenarios_dir)
    hz_het_cfg = _ensure_hangzhou_hetero_repaired(staged_dir, source_dir)

    paths: dict[str, Path] = {
        "hangzhou_4x4_repaired": staged_dir / "hangzhou_4x4_repaired/hangzhou_aligned.sumocfg",
        "hangzhou_4x4_hetero_repaired": hz_het_cfg,
        "atlanta_1x5": source_dir / "atlanta_1x5/atlanta_1x5.sumocfg",
        "cologne1": source_dir / "cologne1/cologne1.sumocfg",
        "cologne3": source_dir / "cologne3/cologne3.sumocfg",
        "ingolstadt7": source_dir / "ingolstadt7/ingolstadt7.sumocfg",
        "grid4x4": source_dir / "grid4x4/grid4x4.sumocfg",
        "arterial4x4": source_dir / "arterial4x4/arterial4x4.sumocfg",
    }
    if must_exist:
        for name, cfg in paths.items():
            if not cfg.is_file():
                raise FileNotFoundError(f"Missing source sumocfg for {name}: {cfg}")
    return paths


def resolve_target_scenarios(
    *,
    staged_scenarios_dir: Path = DEFAULT_STAGED_SCENARIOS_DIR,
    ext_targets_dir: Path = DEFAULT_EXT_TARGETS_DIR,
    families: Sequence[str] | None = None,
    must_exist: bool = True,
) -> dict[str, Path]:
    """Resolve target `.sumocfg` paths for LA, Jinan (3 demand regimes), and Salt Lake City."""
    staged_dir = Path(staged_scenarios_dir)
    ext_dir = Path(ext_targets_dir)
    selected_fams = tuple(TARGET_FAMILIES) if families is None else tuple(families)

    candidate_map: dict[str, Path] = {
        "la_1x4": staged_dir / "la_1x4/la_1x4.sumocfg",
        "jinan_3x4_real": staged_dir / "jinan_3x4_real/jinan_3x4_real.sumocfg",
        "jinan_3x4_real_2000": staged_dir / "jinan_3x4_real_2000/jinan_3x4_real_2000.sumocfg",
        "jinan_3x4_real_2500": staged_dir / "jinan_3x4_real_2500/jinan_3x4_real_2500.sumocfg",
        "saltlake_400s_peak": _resolve_saltlake_cfg(ext_dir, "saltlake_400s_peak"),
        "saltlake_state_peak": _resolve_saltlake_cfg(ext_dir, "saltlake_state_peak"),
    }

    paths: dict[str, Path] = {}
    for fam in selected_fams:
        if fam not in TARGET_FAMILIES:
            raise ValueError(f"Unknown target family {fam!r}")
        for scen in TARGET_FAMILIES[fam]:
            cfg = candidate_map[scen]
            if must_exist and not cfg.is_file():
                raise FileNotFoundError(f"Missing target sumocfg for {scen}: {cfg}")
            paths[scen] = cfg
    return paths


def resolve_all_route_a_scenarios(
    *,
    staged_scenarios_dir: Path = DEFAULT_STAGED_SCENARIOS_DIR,
    source_scenarios_dir: Path = DEFAULT_SOURCE_SCENARIOS_DIR,
    ext_targets_dir: Path = DEFAULT_EXT_TARGETS_DIR,
    must_exist: bool = True,
) -> dict[str, Path]:
    """Resolve all 8 source scenarios + 6 target scenarios into a unified `.sumocfg` dictionary."""
    out = resolve_source_scenarios(
        staged_scenarios_dir=staged_scenarios_dir,
        source_scenarios_dir=source_scenarios_dir,
        must_exist=must_exist,
    )
    out.update(
        resolve_target_scenarios(
            staged_scenarios_dir=staged_scenarios_dir,
            ext_targets_dir=ext_targets_dir,
            must_exist=must_exist,
        )
    )
    return out


def validate_data_and_result_dirs(
    data_dir: Path,
    result_dir: Path,
) -> tuple[Path, Path]:
    """Require disjoint data and result directories."""
    d_abs = Path(data_dir).resolve()
    r_abs = Path(result_dir).resolve()
    if d_abs == r_abs:
        raise ValueError(
            f"--data-dir and --result-dir MUST be separate directories; both resolved to {d_abs}"
        )
    if r_abs.is_relative_to(d_abs) or d_abs.is_relative_to(r_abs):
        raise ValueError(
            f"--data-dir ({d_abs}) and --result-dir ({r_abs}) cannot be nested."
        )
    d_abs.mkdir(parents=True, exist_ok=True)
    r_abs.mkdir(parents=True, exist_ok=True)
    return d_abs, r_abs


def audit_result_dir_hygiene(
    result_dir: Path,
    *,
    max_total_bytes: int = MAX_RESULT_DIR_BYTES_DEFAULT,
    size_limit_files: Iterable[str] | None = None,
) -> dict[str, int | list[str]]:
    """Reject heavy artifacts anywhere and cap the total size of the selected files.

    With no selection, count every file in the result directory.
    """
    r_abs = Path(result_dir).resolve()
    if not r_abs.exists():
        return {"file_count": 0, "total_bytes": 0, "files": []}

    forbidden_found: list[str] = []
    file_names: list[str] = []
    total_bytes = 0
    size_checked_files = set(size_limit_files) if size_limit_files is not None else None
    for item in sorted(r_abs.rglob("*")):
        if not item.is_file():
            continue
        rel = str(item.relative_to(r_abs))
        if size_checked_files is None or rel in size_checked_files:
            file_names.append(rel)
            total_bytes += int(item.stat().st_size)
        if item.suffix.lower() in FORBIDDEN_RESULT_SUFFIXES:
            forbidden_found.append(rel)

    if forbidden_found:
        raise RuntimeError(
            f"SERVER-DATA-ONLY VIOLATION: heavy binary files written into --result-dir ({r_abs}): {forbidden_found}"
        )
    if total_bytes > int(max_total_bytes):
        raise RuntimeError(
            f"--result-dir ({r_abs}) exceeded compact budget: {total_bytes} bytes > {max_total_bytes} bytes"
        )
    return {
        "file_count": len(file_names),
        "total_bytes": total_bytes,
        "files": file_names,
    }
