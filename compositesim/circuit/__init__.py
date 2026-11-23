"""回路コンパイラ。

- 線形: ネットリスト → MNA → 状態空間 → 厳密離散化 (モーダル形)。
- 非線形 (Phase 3): デバイスを非線形ポートに分けて DK 法で離散化し (`NonlinearCircuit`)、実行時は表で表す
  (解の表 `PortTable` = R3、位相別の表 `PhaseTable` = 同期スイッチ回路の R2)。
- 発振器・デジタル部 (Phase 4): 周期定常解と位相感度 (`find_pss`)、タイミング発生の RTL (`TimingGenerator`)。
  参照回路 Ref-1 のネットリストは `ref1`、ブロック分割のモデルは `ref1_sim`。
"""

from .devices import BJTModel, DiodeModel, MOSModel, make_model
from .digital import DigitalConfig, LogicSignals, TimingGenerator
from .discretize import DiscreteModal, ModalSystem, compile_modal, simulate_dense, zoh_dense
from .dk_table import PortTable, build_table, probe_ports, simulate_table
from .mna import CircuitError, Descriptor, StateSpace, build_mna, compile_circuit, to_state_space
from .netlist import Circuit, parse_value
from .nonlinear import ConvergenceError, DiscreteDK, DKModel, ExtDrive, FineDrive, NonlinearCircuit, OperatingPoint
from .oscillator import PSS, find_pss
from .phase_table import PhaseTable, build_phase_table, build_phase_tables, validate_phase_table

__all__ = [
    "BJTModel",
    "Circuit",
    "CircuitError",
    "ConvergenceError",
    "DKModel",
    "Descriptor",
    "DigitalConfig",
    "DiodeModel",
    "DiscreteDK",
    "DiscreteModal",
    "ExtDrive",
    "FineDrive",
    "LogicSignals",
    "MOSModel",
    "ModalSystem",
    "NonlinearCircuit",
    "OperatingPoint",
    "PSS",
    "PhaseTable",
    "PortTable",
    "StateSpace",
    "TimingGenerator",
    "build_mna",
    "build_phase_table",
    "build_phase_tables",
    "build_table",
    "compile_circuit",
    "compile_modal",
    "find_pss",
    "make_model",
    "parse_value",
    "probe_ports",
    "simulate_dense",
    "simulate_table",
    "to_state_space",
    "validate_phase_table",
    "zoh_dense",
]
