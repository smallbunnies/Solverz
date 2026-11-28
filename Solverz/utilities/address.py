from __future__ import annotations

import numpy as np
from typing import Dict, List
from copy import deepcopy
from .type_checker import is_integer


def combine_Address(a1: Address, a2: Address) -> Address:
    a = Address()
    a._lengths = list(a1._lengths) + list(a2._lengths)
    a.object_list = list(a1.object_list) + list(a2.object_list)
    a._name_to_idx = {name: i for i, name in enumerate(a.object_list)}
    a._dirty = True
    return a


class Address:
    """
    Address objects for both equations and variables
    """

    def __init__(self):
        self._lengths: List[int] = []
        self.object_list: List[str] = []
        self._name_to_idx: Dict[str, int] = {}
        self.v_cache: Dict[str, np.ndarray] = dict()
        self._slice_cache: Dict[str, slice] = dict()
        self._dirty: bool = False

    def __setstate__(self, state):
        """Restore both current and pre-refactor pickled ``Address`` instances.

        Older Solverz versions stored ``length_array`` directly in ``__dict__``
        and did not carry ``_lengths``, ``_name_to_idx``, ``_slice_cache``, or
        ``_dirty``. Reconstructing those fields here keeps all pre-rendered
        ``param_and_setting.pkl`` modules and saved ``Vars``/``TimeVars``/solution
        pickles on disk loadable and fully functional.
        """
        state = dict(state)
        legacy_lengths = state.pop('length_array', None)
        self.__dict__.update(state)
        if 'object_list' not in self.__dict__:
            self.object_list = []
        if '_lengths' not in self.__dict__:
            self._lengths = [int(v) for v in legacy_lengths] if legacy_lengths is not None else []
        if '_name_to_idx' not in self.__dict__:
            self._name_to_idx = {name: i for i, name in enumerate(self.object_list)}
        if 'v_cache' not in self.__dict__:
            self.v_cache = {}
        if '_slice_cache' not in self.__dict__:
            self._slice_cache = {}
            self._dirty = True
        elif '_dirty' not in self.__dict__:
            self._dirty = False

    @property
    def length_array(self) -> np.ndarray:
        return np.asarray(self._lengths, dtype=int)

    @length_array.setter
    def length_array(self, values) -> None:
        self._lengths = [int(v) for v in values]
        self._dirty = True

    def _ensure_cache(self) -> None:
        if self._dirty:
            self.update_v_cache()

    def add(self, name: str, length: int = 0):
        if name not in self._name_to_idx:
            self._name_to_idx[name] = len(self.object_list)
            self.object_list.append(name)
            self._lengths.append(int(length))
            self._dirty = True
        else:
            raise KeyError(f"Variable {name} already exists!")

    def __getitem__(self, item):
        if isinstance(item, str):
            v = self.v[item]
            return slice(v[0], v[-1] + 1)

    def __contains__(self, name: object) -> bool:
        return name in self._name_to_idx

    def __len__(self) -> int:
        return len(self.object_list)

    def slice(self, name: str) -> slice:
        """Return the contiguous index ``slice(start, stop)`` for ``name``.

        Unlike ``addr[name]`` (which indexes into ``addr.v[name]`` and raises
        ``IndexError`` on zero-length entries), ``addr.slice(name)`` handles
        zero-length entries as ``slice(start, start)`` and raises ``KeyError``
        for unknown names.
        """
        self._ensure_cache()
        return self._slice_cache[name]

    def slices(self) -> Dict[str, slice]:
        """Return a mapping ``{name: slice(start, stop)}`` in address order."""
        self._ensure_cache()
        return dict(self._slice_cache)

    def derive_alias(self, suffix: str):
        a1 = Address()
        a1.object_list = [var_name + suffix for var_name in self.object_list]
        a1._lengths = list(self._lengths)
        a1._name_to_idx = {name: i for i, name in enumerate(a1.object_list)}
        a1._dirty = True
        return a1

    def update(self, name, length):
        idx = self._name_to_idx.get(name)
        if idx is None:
            raise KeyError(f"Non-existent name {name}, use Address.add() instead")
        self._lengths[idx] = int(length)
        self._dirty = True

    def update_v_cache(self):
        v_cache: Dict[str, np.ndarray] = {}
        slice_cache: Dict[str, slice] = {}
        start = 0
        for name, length in zip(self.object_list, self._lengths):
            stop = start + length
            v_cache[name] = np.arange(start, stop, dtype=int)
            slice_cache[name] = slice(start, stop)
            start = stop
        self.v_cache = v_cache
        self._slice_cache = slice_cache
        self._name_to_idx = {name: i for i, name in enumerate(self.object_list)}
        self._dirty = False

    def inquiry_eqn_name(self, addr: int):
        """
        Given eqn address (number), find the equation name.
        """
        if not is_integer(addr):
            raise ValueError(f"Address should be integer but {addr}!")
        if addr < 0:
            raise ValueError(f"No negative address allowed!")

        current_sum = -1  # The address should start from 0
        for i, value in enumerate(self._lengths):
            current_sum += value
            if current_sum >= addr:
                break
        if addr > current_sum:
            raise ValueError(f"Input address bigger than maximum address {current_sum}!")
        eqn_name = self.object_list[i]
        if addr in self.v[eqn_name].tolist():
            return eqn_name
        else:
            raise ValueError(f"How could this happen?")

    @property
    def v(self) -> Dict[str, np.ndarray]:
        self._ensure_cache()
        return self.v_cache

    def __repr__(self):
        return self.v.__repr__()

    @property
    def size(self):
        return dict(zip(self.object_list, self.length_array))

    @property
    def total_size(self):
        return sum(self._lengths)

    def __eq__(self, other):
        if not isinstance(other, Address):
            return False
        if self.object_list != other.object_list:
            return False
        if not np.all(np.isclose(self.length_array, other.length_array)):
            return False
        return True

    def reorder(self, new_order: List[str]):
        """
        Reorder the elements in the Address according to the given new_order list.

        Parameters:
        -----------
        new_order : list of str
            A list of names specifying the new order of elements.
            Must contain exactly the same elements as self.object_list, with no duplicates.

        Raises:
        -------
        ValueError
            If new_order is invalid (e.g., wrong number of elements, duplicates, or unknown names).
        """
        if len(new_order) != len(self.object_list):
            raise ValueError("The number of elements in new_order must match the current object list.")

        current_set = set(self.object_list)
        new_set = set(new_order)
        if current_set != new_set:
            missing = current_set - new_set
            extra = new_set - current_set
            raise ValueError(f"New order contains unknown elements {extra} or is missing elements {missing}")

        if len(set(new_order)) != len(new_order):
            raise ValueError("New order contains duplicate elements.")

        new_length = [self._lengths[self._name_to_idx[name]] for name in new_order]
        self.object_list = list(new_order)
        self._lengths = new_length
        self._name_to_idx = {name: i for i, name in enumerate(self.object_list)}
        self._dirty = True
