"""回路コンパイラ。

- 線形: ネットリスト → MNA → 状態空間 → 厳密離散化 (モーダル形)。
- 非線形 (Phase 3): デバイスを非線形ポートに分けて DK 法で離散化し (`NonlinearCircuit`)、実行時は表で表す
  (解の表 `PortTable` = R3、位相別の表 `PhaseTable` = 同期スイッチ回路の R2)。
"""

from .devices import BJTModel, DiodeModel, make_model
from .discretize import DiscreteModal, ModalSystem, compile_modal, simulate_dense, zoh_dense
from .dk_table import PortTable, build_table, probe_ports, simulate_table
from .mna import CircuitError, Descriptor, StateSpace, build_mna, compile_circuit, to_state_space
from .netlist import Circuit, parse_value
from .nonlinear import ConvergenceError, DiscreteDK, DKModel, NonlinearCircuit, OperatingPoint
from .phase_table import PhaseTable, build_phase_table, validate_phase_table

__all__ = [
    "BJTModel",
    "Circuit",
    "CircuitError",
    "ConvergenceError",
    "DKModel",
    "Descriptor",
    "DiodeModel",
    "DiscreteDK",
    "DiscreteModal",
    "ModalSystem",
    "NonlinearCircuit",
    "OperatingPoint",
    "PhaseTable",
    "PortTable",
    "StateSpace",
    "build_mna",
    "build_phase_table",
    "build_table",
    "compile_circuit",
    "compile_modal",
    "make_model",
    "parse_value",
    "probe_ports",
    "simulate_dense",
    "simulate_table",
    "to_state_space",
    "validate_phase_table",
    "zoh_dense",
]
