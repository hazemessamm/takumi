"""Corruption of several aligned modalities, where some determine others."""

from __future__ import annotations

import enum
import graphlib
import typing

import numpy as np

from takumi.masking import backend
from takumi.masking.context import CallContext
from takumi.masking.corruptor import Corruptor
from takumi.masking.corruptor import MaskingResult
from takumi.masking.corruptor import _reject_focus_for_diffusion
from takumi.masking.corruptor import _to_result
from takumi.masking.rates import RateDraw
from takumi.masking.rates import ScheduleRate
from takumi.masking.rates import TimestepRatePolicy
from takumi.masking.rates import UniformTimestepRate
from takumi.masking.rates import _checked_rate
from takumi.masking.selectors import Bernoulli
from takumi.masking.selectors import coerce_focus


class _ComponentMode(enum.Enum):
    """How one connected group of modalities is corrupted and weighted.

    Attributes:
        SINGLE: One modality with no links, weighted as `Corruptor` would
            weight it.
        MLM: Linked modalities with no `TimestepRatePolicy`; weights are 1.
        SCHEDULE: Linked `ScheduleRate` modalities, each at the timestep the
            caller passes for it.
        UNIFORM: Linked `UniformTimestepRate` modalities, which share one
            drawn ``t`` per row.

    Example:
        >>> _ComponentMode.SCHEDULE.is_linked_diffusion
        True
        >>> _ComponentMode.SINGLE.is_linked_diffusion
        False
    """

    SINGLE = enum.auto()
    MLM = enum.auto()
    SCHEDULE = enum.auto()
    UNIFORM = enum.auto()

    @property
    def is_linked_diffusion(self) -> bool:
        """Whether the group gets the coupled diffusion weights."""
        return self not in (_ComponentMode.SINGLE, _ComponentMode.MLM)


def spawn(
    seed: int | None,
    modalities: typing.Iterable[str],
) -> dict[str, np.random.Generator]:
    """Derive one independent NumPy ``Generator`` per modality from ``seed``.

    Uses ``np.random.SeedSequence.spawn`` so every modality gets a
    statistically independent random stream while the whole call stays
    reproducible from a single seed.

    Args:
        seed (int | None): Root seed, or None for fresh OS entropy.
        modalities (Iterable[str]): Modality names (order determines stream
            assignment).

    Returns:
        dict[str, np.random.Generator]: One generator per modality name.
    """
    names = list(modalities)
    root = int(seed) if seed is not None else None
    seq = np.random.SeedSequence(root)
    return {
        name: np.random.default_rng(child)
        for name, child in zip(names, seq.spawn(len(names)))
    }


def _parse_dependencies(
    dependencies: typing.Union[str, typing.Iterable[str]],
    names: typing.Iterable[str],
) -> tuple[dict[str, list[str]], list[str]]:
    """Read dependency chains into who-determines-whom and a processing order.

    Each entry is a chain of modality names joined by ``->``, where each
    name determines the next: ``"dna->mrna->proteins"`` means DNA
    determines mRNA and mRNA determines proteins, exactly like the two
    entries ``"dna->mrna"`` and ``"mrna->proteins"``. Separate entries can
    describe unconnected pairs or a modality that determines several
    others. A bare string is a single chain. Spaces around names are
    ignored, and a link given twice counts once.

    Args:
        dependencies (str | Iterable[str]): The chains.
        names (Iterable[str]): Every modality name.

    Returns:
        tuple[dict[str, list[str]], list[str]]: ``determines``, mapping
        every modality to the modalities it determines (empty if none), and
        ``order``, every modality placed after all the modalities it
        determines, so their masks are final before it is forced.

    Raises:
        ValueError: If a chain has fewer than two names or an empty one,
            names an unknown modality, links a modality to itself, or the
            chains form a cycle.

    Example:
        >>> determines, order = _parse_dependencies(
        ...     "dna -> mrna -> proteins", ["proteins", "mrna", "dna", "smiles"])
        >>> determines
        {'proteins': [], 'mrna': ['proteins'], 'dna': ['mrna'], 'smiles': []}
        >>> order
        ['proteins', 'smiles', 'mrna', 'dna']
    """
    names = list(names)
    if isinstance(dependencies, str):
        dependencies = [dependencies]
    determines: dict[str, list[str]] = {name: [] for name in names}
    for chain in dependencies:
        links = [name.strip() for name in chain.split("->")]
        if len(links) < 2 or not all(links):
            raise ValueError(
                f"dependency {chain!r} must look like 'a->b' or 'a->b->c'"
            )
        for name in links:
            if name not in determines:
                raise ValueError(
                    f"dependency {chain!r} names unknown modality {name!r}; "
                    f"modalities are {names}"
                )
        for source, target in zip(links, links[1:]):
            if source == target:
                raise ValueError(
                    f"dependency {chain!r} links {source!r} to itself"
                )
            if target not in determines[source]:
                determines[source].append(target)

    # A modality's predecessors are the modalities it determines, so they
    # come first in the order.
    sorter = graphlib.TopologicalSorter()
    for name in names:
        sorter.add(name, *determines[name])
    try:
        order = list(sorter.static_order())
    except graphlib.CycleError as error:
        # graphlib lists the cycle against the arrows; flip it to match them.
        cycle = "->".join(reversed(error.args[1]))
        raise ValueError(f"dependencies form a cycle: {cycle}") from None
    return determines, order


def _connected_components(
    names: list[str],
    determines: dict[str, list[str]],
) -> list[list[str]]:
    """Partition modalities into undirected connected components."""
    adj: dict[str, list[str]] = {n: [] for n in names}
    for src, targets in determines.items():
        for dst in targets:
            adj[src].append(dst)
            adj[dst].append(src)
    visited: set[str] = set()
    components: list[list[str]] = []
    for name in names:
        if name in visited:
            continue
        comp: list[str] = []
        stack = [name]
        visited.add(name)
        while stack:
            node = stack.pop()
            comp.append(node)
            for nb in adj[node]:
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        components.append(comp)
    return components


def _transitive_descendants(
    names: list[str],
    determines: dict[str, list[str]],
) -> dict[str, list[str]]:
    """For each modality, return itself plus all transitively determined ones."""
    desc: dict[str, list[str]] = {}
    for name in names:
        seen = {name}
        ordered = [name]
        stack = [name]
        while stack:
            u = stack.pop()
            for v in determines[u]:
                if v not in seen:
                    seen.add(v)
                    ordered.append(v)
                    stack.append(v)
        desc[name] = ordered
    return desc


class MultiCorruptor:
    """Coordinated corruptor for multiple aligned modalities with dependencies.

    When modality ``a`` deterministically determines modality ``b`` (declared
    via ``"a->b"``), any eligible position labelled in ``b`` is forced to the
    mask token in ``a`` so the model cannot cheat on predicting ``b`` by
    reading ``a``. Chains like ``"dna->mrna->proteins"`` propagate
    transitively in topological order.

    For MLM (non-schedule rates), all weights are 1. For coupled masked
    diffusion across linked modalities (``MaskOnly`` + independent Bernoulli
    selection + compatible ``ScheduleRate`` or ``UniformTimestepRate``),
    `MultiCorruptor` computes Rao-Blackwellized per-position DAG ELBO weights.
    A token masked by its own modality's draw is weighted by that
    modality's schedule at its timestep; a token masked only because a token
    it determines is masked is weighted by the chance it is revealed
    together with that token.

    Pass a shared ``timestep`` to put every modality at one noise level, or
    a per-modality dict such as ``{"codons": t_c, "proteins": t_p}`` to give
    each its own, in ``[0, 1]``. Drawn independently, they also cover clean
    proteins (``t_p = 0``) and fully masked codons (``t_c = 1``), so one
    model learns joint, codon-optimization, and protein-only generation.
    The weights are exact either way. `UniformTimestepRate` modalities
    always share one drawn ``t``.

    Unmasked positions of linked diffusion modalities get weight ``0.0``;
    standalone and MLM modalities repeat the row's weight along the row, as
    `Corruptor` does.

    Args:
        modalities (Mapping[str, Corruptor]): Named per-modality corruptors.
        dependencies (str | Sequence[str]): Dependency chains such as
            ``"codons->proteins"`` or ``["dna->mrna->proteins"]``.

    Raises:
        TypeError: If any modality is not a `Corruptor`, or a modality that
            determines another lacks a ``mask_token_id``.
        ValueError: If ``modalities`` is empty, ``dependencies`` are invalid
            or cyclic, or linked diffusion modalities have incompatible
            regimes.

    Example:
        >>> import numpy as np
        >>> from takumi.masking import Bernoulli, Corruptor, FixedRate, MaskOnly
        >>> mods = {
        ...     "proteins": Corruptor(FixedRate(0.5), Bernoulli(), MaskOnly(3), [0]),
        ...     "codons": Corruptor(FixedRate(0.5), Bernoulli(), MaskOnly(3), [0]),
        ... }
        >>> mc = MultiCorruptor(mods, "codons->proteins")
        >>> x = {"proteins": np.full((2, 8), 5), "codons": np.full((2, 8), 7)}
        >>> out = mc(x, seed=0)
        >>> bool((out["codons"].masked | ~out["proteins"].masked).all())
        True
    """

    def __init__(
        self,
        modalities: typing.Mapping[str, Corruptor],
        dependencies: typing.Union[str, typing.Sequence[str]] = (),
    ) -> None:
        if not modalities:
            raise ValueError("modalities must contain at least one entry")
        for name, mod in modalities.items():
            if not isinstance(mod, Corruptor):
                raise TypeError(
                    f"modality {name!r} must be a Corruptor, got "
                    f"{type(mod).__name__}"
                )
        self.modalities: dict[str, Corruptor] = dict(modalities)
        self.dependencies = dependencies
        self.determines, self.order = _parse_dependencies(
            dependencies, self.modalities
        )
        for name, targets in self.determines.items():
            if targets and self.modalities[name].corrupt.mask_token_id is None:
                raise TypeError(
                    f"modality {name!r} determines {targets} and may be "
                    f"forced, so its scheme must define mask_token_id"
                )
        self._descendants = _transitive_descendants(
            list(self.modalities), self.determines
        )
        self._components = _connected_components(
            list(self.modalities), self.determines
        )
        self._component_modes = [
            self._classify_component(comp) for comp in self._components
        ]

    def _classify_component(self, comp: list[str]) -> _ComponentMode:
        """Validate and classify a connected component's ELBO regime.

        A modality is diffusion when its rate policy is a
        `TimestepRatePolicy`, and MLM otherwise. A linked component must be
        all one or all the other.
        """
        if len(comp) == 1:
            return _ComponentMode.SINGLE
        mods = [self.modalities[name] for name in comp]
        diffusion = [
            name
            for name, m in zip(comp, mods)
            if isinstance(m.rate, TimestepRatePolicy)
        ]
        if not diffusion:
            return _ComponentMode.MLM
        if len(diffusion) < len(comp):
            mlm = [name for name in comp if name not in diffusion]
            raise ValueError(
                f"linked modalities {comp} mix diffusion rates {diffusion} "
                f"with MLM rates {mlm}; give all of them a "
                f"TimestepRatePolicy, or none"
            )

        # Each Corruptor already checked that its diffusion rate comes with
        # MaskOnly and an unbiased selector. The coupled DAG weights also
        # need every position masked independently, which rules out the
        # ExactCount that Corruptor allows with UniformTimestepRate.
        for name, m in zip(comp, mods):
            if not isinstance(m.select, Bernoulli):
                raise ValueError(
                    f"linked diffusion modality {name!r} requires independent "
                    f"Bernoulli selection, got {type(m.select).__name__}"
                )

        # The coupled weights read each policy's schedule, so only the two
        # built-in diffusion policies are supported for now.
        if all(isinstance(m.rate, ScheduleRate) for m in mods):
            return _ComponentMode.SCHEDULE

        if all(isinstance(m.rate, UniformTimestepRate) for m in mods):
            return _ComponentMode.UNIFORM

        raise ValueError(
            f"linked diffusion modalities {comp} must all use ScheduleRate or "
            f"all use UniformTimestepRate, got "
            f"{[type(m.rate).__name__ for m in mods]}"
        )

    def _resolve_per_modality(
        self,
        arg: typing.Any,
        arg_name: str,
        *,
        broadcast: bool,
    ) -> dict[str, typing.Any]:
        """Normalize a per-modality dict (or optional shared value)."""
        if arg is None:
            return {name: None for name in self.modalities}
        if isinstance(arg, typing.Mapping):
            unknown = set(arg) - set(self.modalities)
            if unknown:
                raise ValueError(
                    f"{arg_name} contains unknown modalities: "
                    f"{sorted(unknown)}; expected subset of "
                    f"{list(self.modalities)}"
                )
            return {name: arg.get(name) for name in self.modalities}
        if broadcast:
            return {name: arg for name in self.modalities}
        raise TypeError(
            f"{arg_name} must be a mapping from modality name to value or "
            f"None, got {type(arg).__name__}"
        )

    def __call__(
        self,
        sequences: typing.Mapping[
            str, typing.Union[np.ndarray, backend.ArrayLike]
        ],
        seed: int | None = None,
        excluded_ids: typing.Optional[
            typing.Mapping[str, typing.Iterable[int]]
        ] = None,
        focus: typing.Optional[
            typing.Mapping[
                str, typing.Union[np.ndarray, backend.ArrayLike, None]
            ]
        ] = None,
        timestep: typing.Any = None,
        index: typing.Any = None,
    ) -> dict[str, MaskingResult]:
        """Corrupt a dict of modality batches with dependency forcing.

        Args:
            sequences (Mapping[str, np.ndarray | ArrayLike]): One ``(B, L)``
                token batch per modality name.
            seed (int | None): Makes the whole multi-modality call bit-exact
                reproducible via independent per-modality spawned streams.
            excluded_ids (Mapping[str, Iterable[int]] | None): Optional
                per-modality override for ``special_token_ids``.
            focus (Mapping[str, np.ndarray | ArrayLike | None] | None):
                Optional per-modality focus masks; not allowed for a
                modality with a `TimestepRatePolicy` rate, linked or not.
            timestep (int | float | np.ndarray | ArrayLike | Mapping | None):
                Shared timestep or per-modality mapping for ``ScheduleRate``,
                in ``[0, 1]`` (e.g. ``{"codons": t_c, "proteins": 0}`` for
                codon optimization).
            index (int | Mapping[str, int | None] | None): Shared or
                per-modality candidate index for ``SampledRate``.

        Returns:
            dict[str, MaskingResult]: One `MaskingResult` per modality,
            matching each input's array/tensor type and device.
        """
        missing = set(self.modalities) - set(sequences)
        extra = set(sequences) - set(self.modalities)
        if missing or extra:
            raise ValueError(
                f"sequences keys {sorted(sequences)} must match modalities "
                f"{sorted(self.modalities)}"
            )

        # Only a framework tensor comes back as one; a nested list, like a
        # NumPy array, comes back as NumPy.
        as_tensor = {
            name: isinstance(sequences[name], backend.ArrayLike)
            for name in self.modalities
        }
        devices = {
            name: backend.device_of(sequences[name])
            if as_tensor[name]
            else None
            for name in self.modalities
        }
        arrays: dict[str, np.ndarray] = {}
        for name in self.modalities:
            arr = backend.to_numpy(sequences[name]).copy()
            if arr.ndim != 2:
                raise ValueError(
                    f"modality {name!r} sequences must be 2-D (B, L), got "
                    f"shape {arr.shape}"
                )
            arrays[name] = arr

        # Linked modalities must share identical (B, L) shapes.
        for src, targets in self.determines.items():
            for dst in targets:
                if arrays[src].shape != arrays[dst].shape:
                    raise ValueError(
                        f"dependent modality {src!r} has shape "
                        f"{arrays[src].shape}, but target {dst!r} has shape "
                        f"{arrays[dst].shape}; linked modalities must have "
                        f"aligned shapes"
                    )

        excluded_map = self._resolve_per_modality(
            excluded_ids, "excluded_ids", broadcast=False
        )
        focus_raw = self._resolve_per_modality(
            focus, "focus", broadcast=False
        )
        for name, mod in self.modalities.items():
            _reject_focus_for_diffusion(mod.rate, focus_raw[name], name)
        focus_map = {
            name: coerce_focus(focus_raw[name], arrays[name].shape)
            for name in self.modalities
        }
        timestep_raw = self._resolve_per_modality(
            timestep, "timestep", broadcast=True
        )
        timestep_map = {
            name: None
            if timestep_raw[name] is None
            else backend.to_numpy(timestep_raw[name])
            for name in self.modalities
        }
        index_map = self._resolve_per_modality(index, "index", broadcast=True)

        # Spawn independent RNG streams: one per modality, plus one shared
        # timestep stream for each linked UniformTimestepRate component.
        uniform_comp_keys = [
            f"__component_{idx}__"
            for idx, mode in enumerate(self._component_modes)
            if mode is _ComponentMode.UNIFORM
        ]
        all_rngs = spawn(seed, list(self.modalities) + uniform_comp_keys)
        rngs = {name: all_rngs[name] for name in self.modalities}

        draw: dict[str, RateDraw] = {}
        eligible: dict[str, np.ndarray] = {}
        selected: dict[str, np.ndarray] = {}

        # Stage 1: draw rates per component. Linked UniformTimestepRate
        # modalities draw one shared t per row; ScheduleRate modalities honor
        # whatever shared or per-modality timestep the caller passed.
        for idx, (comp, mode) in enumerate(
            zip(self._components, self._component_modes)
        ):
            if mode is _ComponentMode.UNIFORM:
                comp_rng = all_rngs[f"__component_{idx}__"]
                batch_size = arrays[comp[0]].shape[0]
                shared_t = 1.0 - comp_rng.random(batch_size)
                for name in comp:
                    sched = self.modalities[name].rate.schedule
                    rates = np.array(
                        [_checked_rate(sched, x, 1.0) for x in shared_t]
                    )
                    w = np.array(
                        [sched.continuous_elbo_weight(x, 1.0) for x in shared_t]
                    )
                    draw[name] = RateDraw(rates, shared_t, w)
            else:
                for name in comp:
                    mod = self.modalities[name]
                    ctx = CallContext(
                        rng=rngs[name],
                        timestep=timestep_map[name],
                        index=index_map[name],
                        batch_size=arrays[name].shape[0],
                    )
                    draw[name] = mod.rate(ctx)

        for name, mod in self.modalities.items():
            eligible[name] = mod.eligible_mask(
                arrays[name], excluded_ids=excluded_map[name]
            )
            selected[name] = mod.select(
                rng=rngs[name],
                rate=draw[name].rate,
                eligible=eligible[name],
                focus=focus_map[name],
            )

        # Stage 2: propagate dependency forcing in topological order
        # (determined targets first, sources after). Checking all proper
        # descendants ensures forcing still propagates even if an
        # intermediate modality holds an ineligible/special token at a
        # position.
        forced: dict[str, np.ndarray | None] = {}
        labelled: dict[str, np.ndarray] = {}
        for name in self.order:
            proper_desc = self._descendants[name][1:]
            if proper_desc:
                forced[name] = eligible[name] & np.logical_or.reduce(
                    [labelled[d] for d in proper_desc]
                )
                labelled[name] = selected[name] | forced[name]
            else:
                forced[name] = None
                labelled[name] = selected[name]

        # Stage 3: compute per-position ELBO weights per component.
        weights_map: dict[str, np.ndarray] = {}
        for comp, mode in zip(self._components, self._component_modes):
            if mode is _ComponentMode.SINGLE:
                name = comp[0]
                weights_map[name] = self.modalities[name].compute_weights(
                    draw[name], eligible[name], selected[name]
                )
            elif mode is _ComponentMode.MLM:
                for name in comp:
                    row_w = np.asarray(draw[name].weights, dtype=np.float32)
                    weights_map[name] = np.repeat(
                        row_w[:, None], arrays[name].shape[1], axis=1
                    )
            else:
                # Coupled diffusion DAG weights.
                is_sink: dict[str, np.ndarray] = {}
                for u in comp:
                    proper_desc = self._descendants[u][1:]
                    if proper_desc:
                        any_desc = np.logical_or.reduce(
                            [labelled[d] for d in proper_desc]
                        )
                        is_sink[u] = labelled[u] & ~any_desc
                    else:
                        is_sink[u] = labelled[u]

                batch_size = arrays[comp[0]].shape[0]
                p_cur: dict[str, np.ndarray] = {}
                w_cont: dict[str, np.ndarray] = {}
                for u in comp:
                    p_cur[u] = np.broadcast_to(
                        np.asarray(draw[u].rate, dtype=np.float64),
                        (batch_size,),
                    )[:, None]
                    w_cont[u] = np.asarray(
                        draw[u].weights, dtype=np.float64
                    )[:, None]
                for m in comp:
                    sink_count = np.zeros(arrays[m].shape, dtype=np.int32)
                    w = np.ones(arrays[m].shape, dtype=np.float64)
                    with np.errstate(invalid="ignore"):
                        for u in self._descendants[m]:
                            in_b = labelled[u]
                            u_sink = is_sink[u]
                            u_non_sink = in_b & ~u_sink
                            sink_count += u_sink
                            w = np.where(u_sink, w * w_cont[u], w)
                            w = np.where(u_non_sink, w * (1.0 - p_cur[u]), w)
                    w = np.where(labelled[m] & (sink_count == 1), w, 0.0)
                    weights_map[m] = w.astype(np.float32)

        # Stage 4: corrupt each modality and wrap results.
        results: dict[str, MaskingResult] = {}
        for name, mod in self.modalities.items():
            labels, split = mod.corrupt_positions(
                rng=rngs[name],
                sequences=arrays[name],
                selected=selected[name],
                forced=forced[name],
            )
            results[name] = _to_result(
                sequences=arrays[name],
                labels=labels,
                split=split,
                timesteps=draw[name].timesteps,
                weights=weights_map[name],
                as_tensor=as_tensor[name],
                device=devices[name],
            )

        return results



            
