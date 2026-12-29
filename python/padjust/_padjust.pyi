from typing import ClassVar, Literal, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

METHODS: tuple[str, ...]

class Pi0:
    def __init__(self) -> None: ...
    @staticmethod
    def bootstrap() -> Pi0: ...
    @staticmethod
    def smoother() -> Pi0: ...
    @staticmethod
    def from_lambda(value: float) -> Pi0: ...
    @staticmethod
    def fixed(value: float) -> Pi0: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...
    def __repr__(self) -> str: ...

class Method:
    Bonferroni: ClassVar[Method]
    Sidak: ClassVar[Method]
    Holm: ClassVar[Method]
    HolmSidak: ClassVar[Method]
    Hochberg: ClassVar[Method]
    Hommel: ClassVar[Method]
    BenjaminiHochberg: ClassVar[Method]
    BH: ClassVar[Method]
    FDR: ClassVar[Method]
    BenjaminiYekutieli: ClassVar[Method]
    BY: ClassVar[Method]
    TwoStageBH: ClassVar[Method]
    TwoStageBKY: ClassVar[Method]
    ALL: ClassVar[tuple[Method, ...]]

    @staticmethod
    def QValue(pi0: Pi0 | None = None) -> Method: ...
    @staticmethod
    def parse(name: str) -> Method: ...
    def as_str(self) -> str: ...
    @overload
    def adjust(
        self,
        pvalues: NDArray[np.float32],
        *,
        n: int | None = None,
        inplace: bool = False,
    ) -> NDArray[np.float32]: ...
    @overload
    def adjust(
        self,
        pvalues: NDArray[np.float64],
        *,
        n: int | None = None,
        inplace: bool = False,
    ) -> NDArray[np.float64]: ...
    @overload
    def adjust(
        self,
        pvalues: ArrayLike,
        *,
        n: int | None = None,
        inplace: Literal[False] = False,
    ) -> NDArray[np.float64]: ...
    def __str__(self) -> str: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

@overload
def padjust(
    pvalues: NDArray[np.float32],
    method: Method | str | None = None,
    *,
    n: int | None = None,
    inplace: bool = False,
) -> NDArray[np.float32]: ...
@overload
def padjust(
    pvalues: NDArray[np.float64],
    method: Method | str | None = None,
    *,
    n: int | None = None,
    inplace: bool = False,
) -> NDArray[np.float64]: ...
@overload
def padjust(
    pvalues: ArrayLike,
    method: Method | str | None = None,
    *,
    n: int | None = None,
    inplace: Literal[False] = False,
) -> NDArray[np.float64]: ...
