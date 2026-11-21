"""回路コンパイラ: ネットリスト → MNA → 状態空間 → 厳密離散化 (モーダル形)。"""

from .discretize import DiscreteModal, ModalSystem, compile_modal, simulate_dense, zoh_dense
from .mna import CircuitError, Descriptor, StateSpace, build_mna, compile_circuit, to_state_space
from .netlist import Circuit, parse_value

__all__ = [
    "Circuit",
    "CircuitError",
    "Descriptor",
    "DiscreteModal",
    "ModalSystem",
    "StateSpace",
    "build_mna",
    "compile_circuit",
    "compile_modal",
    "parse_value",
    "simulate_dense",
    "to_state_space",
    "zoh_dense",
]
