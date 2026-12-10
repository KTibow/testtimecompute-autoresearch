"""Registry of all open-ended research benchmark tasks."""

from __future__ import annotations

from ttc_autoresearch.evals import ResearchTask
from ttc_autoresearch.evals.circuit_synth import CircuitSynthTask
from ttc_autoresearch.evals.commonmark_port import CommonMarkPortTask
from ttc_autoresearch.evals.jq_port import JqPortTask
from ttc_autoresearch.evals.mini_db import MiniDbTask
from ttc_autoresearch.evals.reverse_engineer import ReverseEngineerTask
from ttc_autoresearch.evals.reverse_engineer_v2 import ReverseEngineerV2CompleteTask, ReverseEngineerV2Task
from ttc_autoresearch.evals.reverse_engineer_v3 import ReverseEngineerV3Task
from ttc_autoresearch.evals.spectral_compress import SpectralCompressTask
from ttc_autoresearch.evals.sql_engine import SqlEngineTask
from ttc_autoresearch.evals.superopt import SuperoptTask
from ttc_autoresearch.evals.superopt_v2 import SuperoptV2Task
from ttc_autoresearch.evals.superopt_v3 import SuperoptV3Task
from ttc_autoresearch.evals.vliw_kernel import VliwKernelTask

TASKS: dict[str, ResearchTask] = {
    "vliw_kernel": VliwKernelTask(),
    "spectral_compress": SpectralCompressTask(),
    "circuit_synth": CircuitSynthTask(),
    "mini_db": MiniDbTask(),
    "reverse_engineer": ReverseEngineerTask(),
    "superopt": SuperoptTask(),
    "reverse_engineer_v2": ReverseEngineerV2Task(),
    "superopt_v2": SuperoptV2Task(),
    "reverse_engineer_v2c": ReverseEngineerV2CompleteTask(),
    "reverse_engineer_v3": ReverseEngineerV3Task(),
    "superopt_v3": SuperoptV3Task(),
    "jq_port": JqPortTask(),
    "commonmark_port": CommonMarkPortTask(),
    "sql_engine": SqlEngineTask(),
}


# Tasks under construction: imported lazily by get_task(name) so their modules can be developed independently.
OPTIONAL_TASKS: dict[str, tuple[str, str]] = {
    "riscv_emu": ("ttc_autoresearch.evals.riscv_emu", "RiscvEmuTask"),
    "spec_impl": ("ttc_autoresearch.evals.spec_impl", "SpecImplTask"),
    "scheme_interp": ("ttc_autoresearch.evals.scheme_interp", "SchemeInterpTask"),
    "data_analysis": ("ttc_autoresearch.evals.data_analysis", "DataAnalysisTask"),
    "jq_full": ("ttc_autoresearch.evals.jq_full", "JqFullTask"),
    "spec_impl_blind": ("ttc_autoresearch.evals.blind_variants", "SpecImplBlindTask"),
    "riscv_emu_blind": ("ttc_autoresearch.evals.blind_variants", "RiscvEmuBlindTask"),
    "scheme_interp_blind": ("ttc_autoresearch.evals.blind_variants", "SchemeInterpBlindTask"),
    "jq_full_blind": ("ttc_autoresearch.evals.blind_variants", "JqFullBlindTask"),
    "format_reverse": ("ttc_autoresearch.evals.format_reverse", "FormatReverseTask"),
    "accel_kernels": ("ttc_autoresearch.evals.accel_kernels", "AccelKernelsTask"),
    "kestrel_cc": ("ttc_autoresearch.evals.kestrel_cc", "KestrelCcTask"),
    "storage_recovery": ("ttc_autoresearch.evals.storage_recovery", "StorageRecoveryTask"),
    "vuln_audit": ("ttc_autoresearch.evals.vuln_audit", "VulnAuditTask"),
    "causal_forensics": ("ttc_autoresearch.evals.causal_forensics", "CausalForensicsTask"),
    "kv_autopsy": ("ttc_autoresearch.evals.kv_autopsy", "KvAutopsyTask"),
    "silicon_isa": ("ttc_autoresearch.evals.silicon_isa", "SiliconIsaTask"),
    "detector_calibration": ("ttc_autoresearch.evals.detector_calibration", "DetectorCalibrationTask"),
    "calib_shift": ("ttc_autoresearch.evals.calib_shift", "CalibShiftTask"),
    "catalyst_lab": ("ttc_autoresearch.evals.catalyst_lab", "CatalystLabTask"),
    "catalyst_lab_r5": ("ttc_autoresearch.evals.catalyst_lab", "CatalystLabR5Task"),
    "storage_recovery_nohint":("ttc_autoresearch.evals.ablations", "StorageRecoveryNoHintTask"),
    "storage_recovery_nodocs": ("ttc_autoresearch.evals.ablations", "StorageRecoveryNoDocsTask"),
    "storage_recovery_bare": ("ttc_autoresearch.evals.ablations", "StorageRecoveryBareTask"),
}


def get_task(name: str) -> ResearchTask:
    if name not in TASKS and name in OPTIONAL_TASKS:
        import importlib

        mod, cls = OPTIONAL_TASKS[name]
        TASKS[name] = getattr(importlib.import_module(mod), cls)()
    if name not in TASKS:
        raise KeyError(f"Unknown task {name!r}; available: {list(TASKS) + list(OPTIONAL_TASKS)}")
    return TASKS[name]
