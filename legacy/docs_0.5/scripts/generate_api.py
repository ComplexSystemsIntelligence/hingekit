"""Write docs/api.md from the docstrings of the public objects.

Run:  python scripts/generate_api.py
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import hingekit
from hingekit import constraints, datasets, fuzzy, ols, plotting, processes

GROUPS: dict[str, list[object]] = {
    "Estimators": [hingekit.HingingHyperplaneTree, hingekit.AdditiveHingeRegressor],
    "A single hinge": [
        hingekit.fit_hinge,
        hingekit.HingeFunction,
        hingekit.HingeFit,
        hingekit.HingeNode,
    ],
    "Constraints (`hingekit.constraints`)": [
        constraints.monotone,
        constraints.coefficient_bounds,
        constraints.gain_bounds,
        constraints.shared_coefficients,
        constraints.combine,
    ],
    "Neural networks as rule bases": [
        hingekit.NeuralRuleBase,
        hingekit.SigmoidNetworkRegressor,
        hingekit.SigmoidNetwork,
        hingekit.train_sigmoid_network,
        hingekit.classical_mds,
    ],
    "Support vector regression as a rule base": [
        hingekit.InterpretableSVR,
        hingekit.GaussianRuleBase,
        hingekit.reduced_set,
        hingekit.merge_fuzzy_sets,
        hingekit.refit_consequents,
        hingekit.select_rules,
        hingekit.gaussian_kernel,
    ],
    "Orthogonal least squares and fuzzy sets (`hingekit.ols`, `hingekit.fuzzy`)": [
        ols.forward_selection,
        ols.error_reduction_ratios,
        ols.OLSResult,
        fuzzy.interactive_or,
        fuzzy.sigmoid_membership,
        fuzzy.gaussian_membership,
        fuzzy.jaccard_similarity,
        fuzzy.gaussian_similarity,
    ],
    "Dynamic models": [hingekit.narx_regressors, hingekit.free_run],
    "Predictive control": [
        hingekit.PredictiveController,
        hingekit.run_closed_loop,
        hingekit.local_linear_model,
        hingekit.arx_step_response,
    ],
    "Processes and data (`hingekit.processes`, `hingekit.datasets`)": [
        processes.WaterHeater,
        datasets.make_water_heater,
        datasets.make_hammerstein,
        datasets.make_hinge,
        datasets.make_sinc_surface,
    ],
    "Utilities": [
        hingekit.rmse,
        plotting.style,
        plotting.plot_hinge_tree_1d,
        plotting.plot_tree_1d,
        plotting.plot_regions_2d,
        plotting.plot_additive_units_1d,
        plotting.plot_simulation,
        plotting.plot_closed_loop,
        plotting.plot_memberships,
        plotting.plot_error_reduction,
        plotting.plot_neuron_map,
    ],
}
LISTS = {"Parameters", "Attributes", "Returns", "Other Parameters"}
SKIP_METHODS = {"set_params", "get_params", "get_metadata_routing", "score"}


def inline(text: str) -> str:
    text = re.sub(r":math:`([^`]+)`", r"$\1$", text)
    text = re.sub(r":[a-z]+:`~?([^`]+)`", lambda m: f"`{m.group(1).split('.')[-1]}`", text)
    return text.replace("``", "`")


def italic(text: str) -> str:
    """``text`` in emphasis; an asterisk of its own, outside code, must not end it."""
    parts = inline(text).split("`")
    parts[::2] = [part.replace("*", r"\*") for part in parts[::2]]
    return "*" + "`".join(parts) + "*"


def render(doc: str) -> list[str]:
    lines = inspect.cleandoc(doc).splitlines()
    out: list[str] = []
    section = ""

    def heads_section(k: int) -> bool:
        return k + 1 < len(lines) and bool(lines[k + 1]) and set(lines[k + 1]) == {"-"}

    i = 0
    while i < len(lines):
        line = lines[i]
        if heads_section(i):
            section = line.strip()
            out += ["", f"**{section}**", ""]
            if section == "Examples":
                block = []
                i += 2
                while i < len(lines) and not heads_section(i):
                    block.append(lines[i])
                    i += 1
                while block and not block[-1].strip():
                    block.pop()
                out += ["```pycon", *block, "```"]
                continue
            i += 2
            continue
        if line.strip().startswith(".. math::"):
            # The formula starts on the line of the directive or after a blank line, and
            # runs over the lines that follow and are indented deeper than the directive.
            depth = len(line) - len(line.lstrip())
            formula = [line.split("::", 1)[1].strip()]
            i += 1
            if not formula[0] and i < len(lines) and not lines[i].strip():
                i += 1
            while (
                i < len(lines)
                and lines[i].strip()
                and len(lines[i]) - len(lines[i].lstrip()) > depth
            ):
                formula.append(lines[i].strip())
                i += 1
            out += ["", f"$$ {' '.join(filter(None, formula))} $$", ""]
            continue
        if section in LISTS and line and not line.startswith(" "):
            name, named, kind = line.partition(" : ")
            if named or section != "Returns":
                names = ", ".join(f"`{n.strip()}`" for n in name.split(","))
                out.append(f"- {names}" + (f" ({italic(kind)})" if kind else ""))
            elif i + 1 < len(lines) and lines[i + 1].startswith(" "):
                out.append(f"- {italic(line)}")  # a type; its description follows
            elif re.fullmatch(r"[\w.]+", line):
                out.append(f"- `{line}`")  # a type alone
            else:  # a sentence, which may run over several lines
                while i + 1 < len(lines) and lines[i + 1][:1].strip() and not heads_section(i + 1):
                    i += 1
                    line += " " + lines[i]
                out.append("- " + inline(line))
        elif section in LISTS and line.strip():
            out.append("  " + inline(line.strip()))
        else:
            out.append(inline(line))
        i += 1
    return out


def signature(obj: object, name: str) -> str:
    try:
        sig = str(inspect.signature(obj))
    except (TypeError, ValueError):
        sig = "(...)"
    sig = re.sub(r": '([^']*)'", r": \1", sig)
    sig = re.sub(r" -> '([^']*)'", r" -> \1", sig).replace(" -> None", "")
    sig = re.sub(r"np\.random\.RandomState", "RandomState", sig)
    sig = sig.replace("numpy.", "np.")
    text = f"{name}{sig}"
    if len(text) <= 96:
        return text
    inner = sig[1 : sig.rindex(")")]
    parts, depth, current = [], 0, ""
    for ch in inner:
        depth += ch in "([{"
        depth -= ch in ")]}"
        if ch == "," and depth == 0:
            parts.append(current.strip())
            current = ""
        else:
            current += ch
    parts.append(current.strip())
    return (
        f"{name}(\n"
        + "".join(f"    {part},\n" for part in parts)
        + ")"
        + sig[sig.rindex(")") + 1 :]
    )


def document(obj: object) -> list[str]:
    name = obj.__name__
    out = [f"### `{name}`", "", "```python", signature(obj, name), "```", ""]
    out += render(obj.__doc__ or "")
    if inspect.isclass(obj):
        methods = [
            (n, m)
            for n, m in inspect.getmembers(obj, predicate=inspect.isfunction)
            if not n.startswith("_") and n not in SKIP_METHODS and not n.endswith("_request")
        ]
        if methods:
            out += ["", "**Methods**", ""]
            for n, m in methods:
                first = inline(
                    inspect.cleandoc(m.__doc__ or "").split("\n\n")[0].replace("\n", " ")
                )
                sig = re.sub(r"^\(self(, )?", "(", str(inspect.signature(m)))
                sig = re.sub(r": '([^']*)'", r": \1", sig.split(" -> ")[0])
                out.append(f"- `{n}{sig}`: {first}" if first else f"- `{n}{sig}`")
    return [*out, ""]


def main() -> None:
    lines = [
        "# API reference",
        "",
        f"Generated from the docstrings of hingekit {hingekit.__version__} by",
        "`scripts/generate_api.py`. Arrays are NumPy arrays; a plane is stored as its",
        "coefficients followed by the intercept.",
        "",
        "The estimators inherit `score`, `get_params` and `set_params` from scikit-learn.",
        "",
    ]
    for title, objects in GROUPS.items():
        lines += [f"## {title}", ""]
        for obj in objects:
            lines += document(obj)
    Path(__file__).parent.parent.joinpath("docs", "api.md").write_text(
        "\n".join(lines).rstrip() + "\n"
    )


if __name__ == "__main__":
    main()
