#!/usr/bin/env python
"""Extract image outputs from a Jupyter notebook.

Supports:
- Embedded raster/vector outputs (`image/png`, `image/jpeg`, `image/svg+xml`)
- Plotly JSON outputs (`application/vnd.plotly.v1+json`) exported as PNG/HTML
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from typing import Any


def _as_text(value: Any) -> str:
    if isinstance(value, list):
        return "".join(value)
    return str(value)


def _as_bytes_from_b64(value: Any) -> bytes:
    b64 = _as_text(value)
    return base64.b64decode(b64)


def extract(notebook_path: Path, output_dir: Path) -> dict[str, Any]:
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)

    saved: list[str] = []
    errors: list[str] = []

    plotly_io = None
    try:
        import plotly.io as pio  # type: ignore

        plotly_io = pio
    except Exception:
        plotly_io = None

    for cell_idx, cell in enumerate(notebook.get("cells", [])):
        for out_idx, out in enumerate(cell.get("outputs", [])):
            data = out.get("data", {})
            if not data:
                continue

            for mime, ext in (
                ("image/png", "png"),
                ("image/jpeg", "jpg"),
                ("image/svg+xml", "svg"),
            ):
                if mime not in data:
                    continue
                base_name = f"cell_{cell_idx:03d}_output_{out_idx:02d}_{mime.split('/')[1].replace('+xml', '')}"
                out_path = output_dir / f"{base_name}.{ext}"
                try:
                    if mime == "image/svg+xml":
                        out_path.write_text(_as_text(data[mime]), encoding="utf-8")
                    else:
                        out_path.write_bytes(_as_bytes_from_b64(data[mime]))
                    saved.append(out_path.name)
                except Exception as exc:  # pragma: no cover
                    errors.append(f"{out_path.name}: {exc}")

            if "application/vnd.plotly.v1+json" in data:
                fig_spec = data["application/vnd.plotly.v1+json"]
                base_name = f"cell_{cell_idx:03d}_output_{out_idx:02d}_plotly"
                html_path = output_dir / f"{base_name}.html"
                png_path = output_dir / f"{base_name}.png"

                if plotly_io is None:
                    continue

                try:
                    fig = plotly_io.from_json(json.dumps(fig_spec), skip_invalid=True)
                    fig.write_html(str(html_path), include_plotlyjs="cdn")
                    fig.write_image(str(png_path))
                    saved.extend([html_path.name, png_path.name])
                except Exception as exc:
                    errors.append(f"{png_path.name}: {exc}")

    manifest = {
        "notebook": notebook_path.as_posix(),
        "output_folder": output_dir.as_posix(),
        "saved_file_count": len(saved),
        "saved_files": sorted(saved),
        "error_count": len(errors),
        "errors": errors,
    }

    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract images from notebook outputs.")
    parser.add_argument(
        "--notebook",
        default="notebooks/Notebook10-MLGasLiftOptimization.ipynb",
        help="Path to notebook file.",
    )
    parser.add_argument(
        "--output-dir",
        default="assets/notebook_images",
        help="Folder to write extracted outputs.",
    )
    args = parser.parse_args()

    manifest = extract(Path(args.notebook), Path(args.output_dir))
    print(f"saved_file_count={manifest['saved_file_count']}")
    print(f"error_count={manifest['error_count']}")
    print(f"manifest={Path(args.output_dir) / 'manifest.json'}")


if __name__ == "__main__":
    main()
